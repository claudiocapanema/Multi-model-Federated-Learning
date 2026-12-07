# PFLlib: Personalized Federated Learning Algorithm Library
# Copyright (C) 2021  Jianqing Zhang
import copy
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License along
# with this program; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

import time
import sys
import math
import numpy as np
import random
import os

import pandas as pd
from flcore.clients.client_multifedavgmdh import MultiFedAvgMDHClient, MultiFedAvgClient
from flcore.servers.server_multifedavg import MultiFedAvg
from threading import Thread

from functools import reduce
from typing import List, Tuple

import numpy as np
import numpy.typing as npt

import torch
from torch.nn.parameter import Parameter

from typing import Any, Callable, Dict, List, Optional, Tuple, Union
NDArray = npt.NDArray[Any]
NDArrays = List[NDArray]

from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial import distance

import logging
logging.basicConfig(level=logging.INFO)  # Configure logging
logger = logging.getLogger(__name__)  # Create logger for the module

import numpy.typing as npt

NDArray = npt.NDArray[Any]
NDArrays = List[NDArray]


class MultiFedAvgMDH(MultiFedAvg):
    def __init__(self, args, times, fold_id):
        super().__init__(args, times, fold_id)

        self.homogeneity_degree = [None] * self.ME
        self.fc = [None] * self.ME
        self.il = [None] * self.ME

        # Maximum number of heterogeneous models that can be
        # trained simultaneously.
        #
        # Q_MAX = 1 reproduces the original MultiFedAvg-MDH.
        # Q_MAX >= h allows all heterogeneous models to be trained
        # in the same round.
        self.q_max = max(1, int(getattr(args, "q_max", 1)))

        # Decay regime state: q_max is only updated after every
        # heterogeneous model has been trained under the current regime.
        self._decay_regime_q_max = None
        self._decay_covered_models = set()
        self._decay_rotation_cursor = 0

        # Add MDH scheduling information to the train/test result CSVs.
        mdh_metrics = [
            "# training models",
            "training intensity",
            "training frequency",
            "training models",
        ]
        for metric in mdh_metrics:
            if metric not in self.test_metrics_names:
                self.test_metrics_names.append(metric)
            if metric not in self.train_metrics_names:
                self.train_metrics_names.append(metric)

        for metric_dict in (
            self.results_train_metrics,
            self.results_train_metrics_w,
            self.results_test_metrics,
            self.results_test_metrics_w,
            self.clients_results_test_metrics,
        ):
            for me in range(self.ME):
                for metric in mdh_metrics:
                    metric_dict[me].setdefault(metric, [])

        self.alternated_model_index = None

        self.clients_non_iid_degree()

        print(f"MultiFedAvg-MDH Q_MAX = {self.q_max}")

    def _get_csv_strategy_name(self):
        return f"{self.strategy_name}_qmax{self.q_max}"

    def set_clients(self):

        try:
            for i in range(self.total_clients):
                client = MultiFedAvgMDHClient(self.args, id=i, model=copy.deepcopy(self.global_model), fold_id=self.fold_id)
                self.clients.append(client)

        except Exception as e:
            print("set_clients error")
            print("""Error on line {} {} {}""".format(sys.exc_info()[-1].tb_lineno, type(e).__name__, e))

    def select_clients(self, t):

        try:
            # ---------------------------------------------------------
            # 1. Deterministic client sampling
            # ---------------------------------------------------------
            g = torch.Generator()
            g.manual_seed(t)

            random.seed(t)
            np.random.seed(t)
            torch.manual_seed(t)

            selected_clients = list(
                np.random.choice(
                    self.clients,
                    self.num_training_clients,
                    replace=False
                )
            )

            selected_clients = [
                client.client_id
                for client in selected_clients
            ]

            # ---------------------------------------------------------
            # 2. Identify heterogeneous and homogeneous models
            # ---------------------------------------------------------
            threshold = 0.36

            heterogeneous_models = (
                np.argwhere(
                    self.homogeneity_degree <= threshold
                ).flatten().tolist()
            )

            homogeneous_models = (
                np.argwhere(
                    self.homogeneity_degree > threshold
                ).flatten().tolist()
            )

            # ---------------------------------------------------------
            # 3. Standard MultiFedAvg allocation
            #
            # This branch is preserved when:
            #   - MDH alternation has not started yet
            #   - no heterogeneous models exist
            # ---------------------------------------------------------
            t_change = 1
            if "30" in self.strategy_name:
                t_change = 30
            elif "50" in self.strategy_name:
                t_change = 50
            elif "70" in self.strategy_name:
                t_change = 70
            if t < t_change or len(heterogeneous_models) == 0:
                sc = np.array_split(
                    selected_clients,
                    self.ME
                )

                sc = [
                    list(client_group)
                    for client_group in sc
                ]

                self.n_trained_clients = sum(
                    len(client_group)
                    for client_group in sc
                )

                self._set_training_round_metadata(
                    sc=sc,
                    q_max=self._get_current_q_max(t),
                    me_heterogeneous=len(heterogeneous_models),
                )

                print(
                    f"[Round {t}] "
                    f"# training models={self.round_training_model_count}, "
                    f"training models={self.round_training_model_ids}, "
                    f"training intensity={self.round_training_intensity}, "
                    f"training frequency={self.round_training_frequency}"
                )

                return sc

            # ---------------------------------------------------------
            # 4. Determine the number of heterogeneous models
            #    trained simultaneously
            # ---------------------------------------------------------
            h = len(heterogeneous_models)

            scheduled_q_max = self._get_current_q_max(t)

            if self.strategy_name == "MultiFedAvg-MDH-Decay":
                # Preserve full model coverage when changing q_max.
                # Exception: once the schedule reaches q_max=1, apply it
                # immediately so the decay guarantee is not postponed by
                # the coverage cycle of the previous regime.
                if scheduled_q_max == 1:
                    self._decay_regime_q_max = 1
                    self._decay_covered_models.clear()
                elif (
                        self._decay_regime_q_max is None
                        or len(self._decay_covered_models) >= h
                ):
                    self._decay_regime_q_max = scheduled_q_max
                    self._decay_covered_models.clear()

                current_q_max = self._decay_regime_q_max
            else:
                current_q_max = scheduled_q_max

            q = min(h, current_q_max)

            # ---------------------------------------------------------
            # 5. Determine which heterogeneous models are active.
            # For Decay, use a persistent cursor so a q_max regime is
            # completed before switching to the next scheduled value.
            # ---------------------------------------------------------
            if self.strategy_name == "MultiFedAvg-MDH-Decay":
                start_position = self._decay_rotation_cursor % h
            else:
                rotation_start_round = (
                    50 if "50" in self.strategy_name else 1
                )
                start_position = ((t - rotation_start_round) * q) % h

            active_heterogeneous_models = []
            for offset in range(q):
                position = (start_position + offset) % h
                model_id = heterogeneous_models[position]
                active_heterogeneous_models.append(model_id)

            if self.strategy_name == "MultiFedAvg-MDH-Decay":
                self._decay_covered_models.update(
                    active_heterogeneous_models
                )
                self._decay_rotation_cursor = (
                                                      start_position + q
                                              ) % h

            # ---------------------------------------------------------
            # 6. Preserve the total number of selected clients
            #
            # The original MDH defines the total budget associated
            # with heterogeneous models as:
            #
            #       budget = h * C / ME
            #
            # We preserve this principle.
            #
            # When q models are active, this heterogeneous budget
            # is divided among them.
            # ---------------------------------------------------------
            total_selected_clients = len(selected_clients)

            heterogeneous_budget = int(
                round(
                    h
                    * total_selected_clients
                    / self.ME
                )
            )

            # Safety bounds
            heterogeneous_budget = max(
                0,
                min(
                    heterogeneous_budget,
                    total_selected_clients
                )
            )

            homogeneous_budget = (
                    total_selected_clients
                    - heterogeneous_budget
            )

            # ---------------------------------------------------------
            # 7. Determine client counts for heterogeneous models
            #
            # The budget is distributed as evenly as possible
            # among q active heterogeneous models.
            # ---------------------------------------------------------
            if q > 0:

                base_heterogeneous = (
                        heterogeneous_budget // q
                )

                heterogeneous_remainder = (
                        heterogeneous_budget % q
                )

                heterogeneous_client_counts = []

                for i in range(q):

                    n_clients = base_heterogeneous

                    if i < heterogeneous_remainder:
                        n_clients += 1

                    heterogeneous_client_counts.append(
                        n_clients
                    )

            else:

                heterogeneous_client_counts = []

            # ---------------------------------------------------------
            # 8. Determine client counts for homogeneous models
            #
            # The remaining client budget is distributed as evenly
            # as possible among homogeneous models.
            # ---------------------------------------------------------
            number_homogeneous = len(
                homogeneous_models
            )

            if number_homogeneous > 0:

                base_homogeneous = (
                        homogeneous_budget
                        // number_homogeneous
                )

                homogeneous_remainder = (
                        homogeneous_budget
                        % number_homogeneous
                )

                homogeneous_client_counts = {}

                for i, me in enumerate(
                        homogeneous_models
                ):

                    n_clients = base_homogeneous

                    if i < homogeneous_remainder:
                        n_clients += 1

                    homogeneous_client_counts[me] = (
                        n_clients
                    )

            else:

                homogeneous_client_counts = {}

            # ---------------------------------------------------------
            # 9. Build the allocation
            # ---------------------------------------------------------
            training_intensity = [0] * self.ME

            # Homogeneous models
            for me in homogeneous_models:
                training_intensity[me] = (
                    homogeneous_client_counts[me]
                )

            # Active heterogeneous models
            for i, me in enumerate(
                    active_heterogeneous_models
            ):
                training_intensity[me] = (
                    heterogeneous_client_counts[i]
                )

            # ---------------------------------------------------------
            # 10. Assign unique clients sequentially
            #
            # Important:
            # Unlike the previous implementation, the pointer i
            # is incremented after every allocation so that the
            # same selected client is never assigned to multiple
            # models in the same round.
            # ---------------------------------------------------------
            sc = [[] for _ in range(self.ME)]

            client_pointer = 0

            # Keep model order deterministic
            for me in range(self.ME):

                n_clients = training_intensity[me]

                if n_clients <= 0:
                    continue

                client_group = selected_clients[
                    client_pointer:
                    client_pointer + n_clients
                ]

                sc[me] = list(client_group)

                client_pointer += n_clients

            # ---------------------------------------------------------
            # 11. Sanity check
            # ---------------------------------------------------------
            self.n_trained_clients = sum(
                len(client_group)
                for client_group in sc
            )

            if self.n_trained_clients != total_selected_clients:
                raise RuntimeError(
                    "Invalid MultiFedAvg-MDH client allocation: "
                    f"expected {total_selected_clients} clients, "
                    f"but allocated {self.n_trained_clients}."
                )

            # ---------------------------------------------------------
            # 12. Logging and CSV metadata
            # ---------------------------------------------------------
            self._set_training_round_metadata(
                sc=sc,
                q_max=current_q_max,
                me_heterogeneous=h,
            )

            print(
                f"[Round {t}] "
                f"heterogeneous={heterogeneous_models}, "
                f"active_heterogeneous={active_heterogeneous_models}, "
                f"q_max_scheduled={scheduled_q_max}, "
                f"q_max_effective={current_q_max}, "
                f"# training models={self.round_training_model_count}, "
                f"training models={self.round_training_model_ids}, "
                f"training intensity={self.round_training_intensity}, "
                f"training frequency={self.round_training_frequency}"
            )

            return sc

        except Exception as e:

            print("select_clients error")

            print(
                "Error on line {} {} {}".format(
                    sys.exc_info()[-1].tb_lineno,
                    type(e).__name__,
                    e
                )
            )

            raise

    def _set_training_round_metadata(self, sc, q_max, me_heterogeneous=None):
        """Store scheduling metadata for the current communication round."""
        active_models = [
            me for me, clients in enumerate(sc)
            if len(clients) > 0
        ]

        # Per-model intensity is the number of clients assigned to that model.
        self.round_training_intensity = [
            len(clients) for clients in sc
        ]
        self.round_training_model_ids = active_models
        self.round_training_model_count = len(active_models)

        # Requested definition: q_max / ME.
        self.round_training_frequency = float(q_max) / float(max(1, self.ME))

    def add_metrics(self, server_round, metrics_aggregated, me):
        """Attach MDH scheduling metadata to each model's CSV row."""
        try:
            metrics_aggregated[me]["# training models"] = (
                self.round_training_model_count
            )
            metrics_aggregated[me]["training intensity"] = (
                self.round_training_intensity[me]
            )
            metrics_aggregated[me]["training frequency"] = (
                self.round_training_frequency
            )
            metrics_aggregated[me]["training models"] = str(
                self.round_training_model_ids
            )

            super().add_metrics(server_round, metrics_aggregated, me)

        except Exception as e:
            print("MultiFedAvgMDH.add_metrics error")
            print(
                "Error on line {} {} {}".format(
                    sys.exc_info()[-1].tb_lineno,
                    type(e).__name__,
                    e,
                )
            )
            raise

    def _get_current_q_max(self, t):
        """
        Linear schedule for MultiFedAvg-MDH-Decay.

        Starts with all heterogeneous models active and reaches q_max=1
        halfway through the configured training horizon. It remains 1
        for the rest of training.
        """
        if self.strategy_name != "MultiFedAvg-MDH-Decay":
            return self.q_max

        if self.ME <= 1:
            return 1

        total_rounds = max(1, int(self.number_of_rounds))
        decay_horizon = max(1.0, 0.5 * total_rounds)

        # t is zero-based in select_clients; clamp it to the decay horizon.
        current_round = min(max(float(t), 0.0), decay_horizon)

        progress = current_round / decay_horizon
        scheduled_q_max = self.ME - (self.ME - 1) * progress

        return max(1, min(self.ME, int(math.ceil(scheduled_q_max))))

    def clients_non_iid_degree(self):

        num_samples = {me: [] for me in range(self.ME)}
        fc = {me: [] for me in range(self.ME)}
        il = {me: [] for me in range(self.ME)}
        for client in self.clients:

            for me in range(self.ME):

                num_samples[me].append(client.num_examples[me])
                fc[me].append(client.fc_ME[me])
                il[me].append(client.il_ME[me])

        for me in range(self.ME):
            fc[me] = self._weighted_average(fc[me], num_samples[me])
            il[me] = self._weighted_average(il[me], num_samples[me])

            self.homogeneity_degree[me] = (fc[me] + (1 - il[me])) / 2
            self.fc[me] = fc[me]
            self.il[me] = il[me]
        print(f"fc {fc} il {il}  homogeneity degree {self.homogeneity_degree}")
        self.homogeneity_degree = np.array(self.homogeneity_degree)

    def _weighted_average(self, values, weights):

        try:
            values = np.array([i * j for i, j in zip(values, weights)])
            values = np.sum(values) / np.sum(weights)
            return float(values)

        except Exception as e:
            logger.error("_weighted_average error")
            logger.error("""Error on line {} {} {}""".format(sys.exc_info()[-1].tb_lineno, type(e).__name__, e))