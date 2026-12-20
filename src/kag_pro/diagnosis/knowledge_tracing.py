"""Bayesian Knowledge Tracing — track student mastery and question difficulty."""

from collections import defaultdict


class KnowledgeTracer:
    """Bayesian Knowledge Tracing model for tracking student knowledge state.

    Standard BKT with four parameters per skill:
    - p_init:  Probability student already knows the skill before instruction
    - p_learn: Probability student learns the skill from a single practice opportunity
    - p_guess: Probability student guesses correctly when they don't know
    - p_slip:  Probability student slips (makes error) when they do know

    After each answer, updates P(know) using Bayes' theorem.
    """

    def __init__(self, p_init: float = 0.3, p_learn: float = 0.15, p_guess: float = 0.2, p_slip: float = 0.1):
        self.p_init = p_init
        self.p_learn = p_learn
        self.p_guess = p_guess
        self.p_slip = p_slip
        self._knowledge: dict[str, float] = defaultdict(lambda: p_init)
        self._history: list[dict] = []

    def update(self, knowledge_point: str, correct: bool) -> dict:
        """Update knowledge state after observing a correct/incorrect answer.

        Returns: updated state dict with {p_know, predicted_prob, mastery_level}
        """
        p_know = self._knowledge[knowledge_point]

        # Predict probability of correct answer (before observing)
        p_correct = p_know * (1 - self.p_slip) + (1 - p_know) * self.p_guess

        # Update P(know) using Bayes' theorem
        if correct:
            p_know_given_obs = (p_know * (1 - self.p_slip)) / p_correct
        else:
            p_know_given_obs = (p_know * self.p_slip) / (1 - p_correct)

        # Add learning opportunity effect
        p_know_new = p_know_given_obs + (1 - p_know_given_obs) * self.p_learn

        self._knowledge[knowledge_point] = p_know_new

        mastery = self._mastery_level(p_know_new)
        record = {
            "knowledge_point": knowledge_point,
            "correct": correct,
            "p_know_before": round(p_know, 3),
            "p_know_after": round(p_know_new, 3),
            "p_predicted": round(p_correct, 3),
            "mastery": mastery,
        }
        self._history.append(record)
        return record

    def predict(self, knowledge_point: str) -> float:
        """Predict probability of correct answer for a given skill."""
        p_know = self._knowledge[knowledge_point]
        return p_know * (1 - self.p_slip) + (1 - p_know) * self.p_guess

    def get_mastery(self, knowledge_point: str) -> str:
        return self._mastery_level(self._knowledge[knowledge_point])

    def get_all_mastery(self) -> dict[str, dict]:
        return {
            kp: {
                "p_know": round(p, 3),
                "mastery": self._mastery_level(p),
            }
            for kp, p in sorted(self._knowledge.items(), key=lambda x: -x[1])
        }

    def get_weakest(self, n: int = 3) -> list[tuple[str, float]]:
        """Return the n weakest knowledge points."""
        sorted_kp = sorted(self._knowledge.items(), key=lambda x: x[1])
        return [(kp, round(p, 3)) for kp, p in sorted_kp[:n]]

    def get_learning_curve(self, knowledge_point: str) -> list[float]:
        """Extract learning curve for a knowledge point from history."""
        return [
            h["p_know_after"]
            for h in self._history
            if h["knowledge_point"] == knowledge_point
        ]

    @staticmethod
    def _mastery_level(p_know: float) -> str:
        if p_know >= 0.85:
            return "mastered"
        elif p_know >= 0.65:
            return "proficient"
        elif p_know >= 0.40:
            return "developing"
        else:
            return "beginner"


class DifficultyEstimator:
    """Estimate question difficulty based on student performance data."""

    def __init__(self):
        self._attempts: dict[str, list[int]] = defaultdict(list)

    def record(self, question_id: str, correct: bool):
        self._attempts[question_id].append(1 if correct else 0)

    def estimate(self, question_id: str) -> float:
        """Estimate difficulty as 1 - success_rate. Returns 0-1 (higher = harder)."""
        attempts = self._attempts.get(question_id, [])
        if not attempts:
            return 0.5  # Default medium difficulty
        return round(1.0 - sum(attempts) / len(attempts), 3)

    def get_top_hard(self, n: int = 5) -> list[tuple[str, float]]:
        scores = {qid: self.estimate(qid) for qid in self._attempts}
        return sorted(scores.items(), key=lambda x: -x[1])[:n]

    def get_top_easy(self, n: int = 5) -> list[tuple[str, float]]:
        scores = {qid: self.estimate(qid) for qid in self._attempts}
        return sorted(scores.items(), key=lambda x: x[1])[:n]


class DeepKnowledgeTracer:
    """Deep Knowledge Tracing (DKT) — LSTM-based neural model.

    Based on: Piech et al., "Deep Knowledge Tracing", NIPS 2015.
    Uses masked ``BCEWithLogitsLoss`` (supervising strictly on the observed next skill)
    and optional post-hoc Temperature Scaling fitted on a held-out validation split.
    """

    def __init__(
        self,
        hidden_size: int = 32,
        learning_rate: float = 0.01,
        temperature: float = 1.0,
    ):
        self.hidden_size = hidden_size
        self.lr = learning_rate
        self.temperature: float = float(temperature)
        self._model = None
        self._skill_map: dict[str, int] = {}
        self._next_id = 0
        self._trained = False
        self.train_history: list[dict] = []

    def _skill_id(self, name: str) -> int:
        if name not in self._skill_map:
            self._skill_map[name] = self._next_id
            self._next_id += 1
        return self._skill_map[name]

    @property
    def num_skills(self) -> int:
        return max(1, self._next_id)

    @staticmethod
    def _build_dkt_model(input_size: int, hidden_size: int, n_skills: int):
        import torch.nn as nn
        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

        class DKTModel(nn.Module):
            def __init__(self, input_sz: int, hidden_sz: int, n_sk: int):
                super().__init__()
                self.lstm = nn.LSTM(input_sz, hidden_sz, batch_first=True)
                self.fc = nn.Linear(hidden_sz, n_sk)

            def forward(self, x):
                out, _ = self.lstm(x)  # (B, T, H)
                return self.fc(out)    # (B, T, n_skills) raw logits

            def forward_logits(self, x):
                return self.forward(x)

            def forward_packed(self, x_padded, lengths):
                packed = pack_padded_sequence(
                    x_padded, lengths.cpu(), batch_first=True, enforce_sorted=False
                )
                packed_out, _ = self.lstm(packed)
                out, _ = pad_packed_sequence(
                    packed_out, batch_first=True, total_length=x_padded.size(1)
                )
                return self.fc(out)

        return DKTModel(input_size, hidden_size, n_skills)

    def _encode_steps(self, steps: list[tuple[str, bool | int]]):
        """Encode ``[(skill, correct), ...]`` into a ``(T, 2 * n_skills)`` float32 tensor."""
        import torch

        n_skills = self.num_skills
        input_size = n_skills * 2
        t_len = len(steps)
        x_seq = torch.zeros((t_len, input_size), dtype=torch.float32)
        if t_len == 0:
            return x_seq
        sids = torch.tensor(
            [self._skill_map.get(skill, 0) for skill, _ in steps], dtype=torch.long
        )
        corrs = torch.tensor(
            [float(bool(corr)) for _, corr in steps], dtype=torch.float32
        )
        idx = torch.arange(t_len, dtype=torch.long)
        x_seq[idx, sids] = 1.0
        x_seq[idx, n_skills + sids] = corrs
        return x_seq

    def _prepare_masked_examples(self, sequences: list, *, allow_new_skills: bool) -> list[tuple]:
        """Build ``(x_seq, target_sids, target_y, valid_mask)`` tensors for masked supervision."""
        import torch

        prepared = []
        for seq in sequences:
            if len(seq) < 2:
                continue
            if allow_new_skills:
                for skill, _ in seq:
                    self._skill_id(skill)
            x_seq = self._encode_steps(seq[:-1])
            target_sids = []
            target_y = []
            valid_mask = []
            for next_skill, next_correct in seq[1:]:
                sid = self._skill_map.get(next_skill)
                if sid is None:
                    target_sids.append(0)
                    target_y.append(0.0)
                    valid_mask.append(False)
                else:
                    target_sids.append(sid)
                    target_y.append(float(bool(next_correct)))
                    valid_mask.append(True)
            if any(valid_mask):
                prepared.append(
                    (
                        x_seq,
                        torch.tensor(target_sids, dtype=torch.long),
                        torch.tensor(target_y, dtype=torch.float32),
                        torch.tensor(valid_mask, dtype=torch.bool),
                    )
                )
        return prepared

    def _masked_batch_loss(self, batch: list[tuple], loss_fn):
        import torch
        from torch.nn.utils.rnn import pad_sequence

        xs, sids_list, ys_list, masks_list = zip(*batch)
        lengths = torch.tensor([x.size(0) for x in xs], dtype=torch.long)
        if len(batch) == 1:
            logits = self._model.forward_logits(xs[0].unsqueeze(0)).squeeze(0)
            selected = logits[torch.arange(sids_list[0].size(0)), sids_list[0]]
            valid = masks_list[0]
            return loss_fn(selected[valid], ys_list[0][valid])

        x_pad = pad_sequence(xs, batch_first=True, padding_value=0.0)
        sids_pad = pad_sequence(sids_list, batch_first=True, padding_value=0)
        ys_pad = pad_sequence(ys_list, batch_first=True, padding_value=0.0)
        masks_pad = pad_sequence(masks_list, batch_first=True, padding_value=False)

        logits = self._model.forward_packed(x_pad, lengths)
        selected = logits.gather(dim=2, index=sids_pad.unsqueeze(-1)).squeeze(-1)
        return loss_fn(selected[masks_pad], ys_pad[masks_pad])

    def _eval_masked_nll(self, examples: list[tuple]) -> float:
        import torch
        import torch.nn as nn

        if not examples or self._model is None:
            return 0.0
        self._model.eval()
        loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
        total_loss = 0.0
        total_n = 0
        with torch.no_grad():
            for start in range(0, len(examples), 64):
                batch = examples[start : start + 64]
                xs, sids_list, ys_list, masks_list = zip(*batch)
                lengths = torch.tensor([x.size(0) for x in xs], dtype=torch.long)
                from torch.nn.utils.rnn import pad_sequence

                x_pad = pad_sequence(xs, batch_first=True, padding_value=0.0)
                sids_pad = pad_sequence(sids_list, batch_first=True, padding_value=0)
                ys_pad = pad_sequence(ys_list, batch_first=True, padding_value=0.0)
                masks_pad = pad_sequence(masks_list, batch_first=True, padding_value=False)
                logits = self._model.forward_packed(x_pad, lengths)
                selected = logits.gather(dim=2, index=sids_pad.unsqueeze(-1)).squeeze(-1)
                total_loss += float(loss_fn(selected[masks_pad], ys_pad[masks_pad]).item())
                total_n += int(masks_pad.sum().item())
        return total_loss / max(total_n, 1)

    def fit(
        self,
        sequences: list,
        epochs: int = 20,
        *,
        batch_size: int = 32,
        seed: int = 42,
        val_sequences: list | None = None,
        patience: int | None = None,
        grad_clip: float = 5.0,
    ) -> dict:
        """Train on student interaction sequences using masked BCEWithLogitsLoss."""
        import copy
        import random

        import torch
        import torch.nn as nn

        torch.manual_seed(seed)
        rng = random.Random(seed)

        # Build complete skill vocabulary first so input_size is fixed before tensor encoding
        for seq in sequences:
            for skill, _ in seq:
                self._skill_id(skill)

        n_skills = self.num_skills
        input_size = n_skills * 2

        examples = self._prepare_masked_examples(sequences, allow_new_skills=False)
        if not examples:
            return {"epochs_run": 0, "best_val_loss": None}

        val_examples = (
            self._prepare_masked_examples(val_sequences, allow_new_skills=False)
            if val_sequences
            else []
        )

        self._model = self._build_dkt_model(input_size, self.hidden_size, n_skills)
        self.temperature = 1.0
        self.train_history = []
        opt = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        loss_fn = nn.BCEWithLogitsLoss()

        eff_batch_size = max(1, batch_size)
        best_val_loss: float | None = None
        best_state = None
        stale_epochs = 0
        epochs_run = 0

        for epoch in range(epochs):
            self._model.train()
            order = list(range(len(examples)))
            rng.shuffle(order)

            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, len(order), eff_batch_size):
                batch = [examples[i] for i in order[start : start + eff_batch_size]]
                opt.zero_grad()
                loss = self._masked_batch_loss(batch, loss_fn)
                loss.backward()
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self._model.parameters(), grad_clip)
                opt.step()
                epoch_loss += float(loss.item())
                n_batches += 1

            epochs_run = epoch + 1
            mean_train_loss = epoch_loss / max(n_batches, 1)
            entry: dict[str, float | int] = {
                "epoch": epochs_run,
                "train_loss": round(mean_train_loss, 5),
            }

            if val_examples:
                val_loss = self._eval_masked_nll(val_examples)
                entry["val_loss"] = round(val_loss, 5)
                if best_val_loss is None or val_loss < best_val_loss - 1e-5:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy(self._model.state_dict())
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if patience is not None and stale_epochs >= patience:
                        self.train_history.append(entry)
                        break

            self.train_history.append(entry)

        if best_state is not None:
            self._model.load_state_dict(best_state)

        self._model.eval()
        self._trained = True
        return {
            "epochs_run": epochs_run,
            "best_val_loss": round(best_val_loss, 5) if best_val_loss is not None else None,
        }

    def predict_logits_sequence(self, sequence: list[tuple[str, bool]]) -> list[tuple[str, float]]:
        """Teacher-forced raw logits: for each step t >= 1, raw logit for ``sequence[t]``."""
        if not self.is_trained or len(sequence) < 2:
            return []
        import torch

        self._model.eval()
        x_tensor = self._encode_steps(sequence[:-1]).unsqueeze(0)
        with torch.no_grad():
            logits = self._model.forward_logits(x_tensor)[0]
        out: list[tuple[str, float]] = []
        for t in range(1, len(sequence)):
            next_skill = sequence[t][0]
            target_sid = self._skill_map.get(next_skill)
            if target_sid is None:
                continue
            out.append((next_skill, float(logits[t - 1, target_sid].item())))
        return out

    def fit_temperature(self, val_sequences: list) -> dict:
        """Fit scalar Temperature Scaling ``T in [0.1, 10.0]`` minimizing NLL on validation sequences."""
        import math

        import torch
        import torch.nn as nn

        if not self.is_trained:
            raise RuntimeError("DeepKnowledgeTracer must be trained before fitting temperature.")

        self._model.eval()
        val_logits: list[float] = []
        val_labels: list[float] = []
        with torch.no_grad():
            for seq in val_sequences:
                if len(seq) < 2:
                    continue
                x_tensor = self._encode_steps(seq[:-1]).unsqueeze(0)
                logits = self._model.forward_logits(x_tensor)[0]
                for t in range(1, len(seq)):
                    next_skill, next_correct = seq[t]
                    target_sid = self._skill_map.get(next_skill)
                    if target_sid is None:
                        continue
                    val_logits.append(float(logits[t - 1, target_sid].item()))
                    val_labels.append(float(bool(next_correct)))

        if not val_logits:
            self.temperature = 1.0
            return {"temperature": 1.0, "val_n": 0, "nll_before": None, "nll_after": None}

        logits_t = torch.tensor(val_logits, dtype=torch.float32)
        labels_t = torch.tensor(val_labels, dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss()

        nll_before = float(loss_fn(logits_t, labels_t).item())
        min_log_t = math.log(0.1)
        max_log_t = math.log(10.0)
        log_temp = torch.zeros(1, dtype=torch.float32, requires_grad=True)

        optimizer = torch.optim.LBFGS(
            [log_temp], lr=0.1, max_iter=50, line_search_fn="strong_wolfe"
        )

        def closure():
            optimizer.zero_grad()
            clamped_log_t = log_temp.clamp(min=min_log_t, max=max_log_t)
            loss = loss_fn(logits_t / torch.exp(clamped_log_t), labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)

        with torch.no_grad():
            candidate_t = float(torch.exp(log_temp.clamp(min=min_log_t, max=max_log_t)).item())
            if not math.isfinite(candidate_t):
                candidate_t = 1.0
            nll_after = float(loss_fn(logits_t / candidate_t, labels_t).item())
            if not math.isfinite(nll_after) or nll_after > nll_before:
                candidate_t = 1.0
                nll_after = nll_before

        self.temperature = candidate_t
        return {
            "temperature": round(self.temperature, 6),
            "val_n": len(val_labels),
            "nll_before": round(nll_before, 6),
            "nll_after": round(nll_after, 6),
        }

    def predict(self, skill_name: str, history: list) -> float:
        """Predict calibrated P(correct) for skill given interaction history."""
        if not self._trained or not history:
            return 0.5
        import torch

        self._model.eval()
        x_tensor = self._encode_steps(history).unsqueeze(0)
        with torch.no_grad():
            logits = self._model.forward_logits(x_tensor)
            target_sid = self._skill_map.get(skill_name, 0)
            logit = logits[0, -1, target_sid]
            temp = max(float(self.temperature), 1e-6)
            return float(torch.sigmoid(logit / temp).item())

    def get_all_predictions(self, skill_names: list, history: list) -> dict:
        return {sk: self.predict(sk, history) for sk in skill_names}

    @property
    def is_trained(self) -> bool:
        return self._trained and self._model is not None

    @property
    def skill_to_idx(self) -> dict:
        """Trained skill vocabulary. Anything outside it must not be scored by DKT."""
        return self._skill_map

    def predict_sequence(self, sequence: list[tuple[str, bool]]) -> list[tuple[str, float]]:
        """Teacher-forced calibrated predictions: for each step t, P(correct at t+1) for the next skill.

        Returns `(next_skill, prob)` for every t in [0, len-2]. One forward pass per sequence —
        used by the offline benchmark and cheap enough for serving.
        """
        import math

        raw_pairs = self.predict_logits_sequence(sequence)
        if not raw_pairs:
            return []
        temp = max(float(self.temperature), 1e-6)
        out: list[tuple[str, float]] = []
        for next_skill, logit in raw_pairs:
            scaled = max(min(logit / temp, 60.0), -60.0)
            prob = 1.0 / (1.0 + math.exp(-scaled))
            out.append((next_skill, float(prob)))
        return out

    def save(self, model_path: str, map_path: str) -> None:
        """Persist LSTM weights, temperature scaling scalar, and skill-id map (JSON)."""
        import json
        from pathlib import Path

        import torch

        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self._model.state_dict() if self._model is not None else None,
                "hidden_size": self.hidden_size,
                "skill_map": self._skill_map,
                "temperature": float(self.temperature),
            },
            model_path,
        )
        Path(map_path).write_text(json.dumps(self._skill_map, ensure_ascii=False), encoding="utf-8")

    def load(self, model_path: str) -> "DeepKnowledgeTracer":
        import torch

        payload = torch.load(model_path, map_location="cpu", weights_only=False)
        self.hidden_size = payload["hidden_size"]
        self._skill_map = payload["skill_map"]
        self.temperature = float(payload.get("temperature", 1.0))
        self._next_id = max(self._skill_map.values()) + 1 if self._skill_map else 0
        n_skills = self.num_skills
        input_size = n_skills * 2

        model = self._build_dkt_model(input_size, self.hidden_size, n_skills)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        self._model = model
        self._trained = True
        return self



class EMKnowledgeTracer(KnowledgeTracer):
    """BKT with EM-fitted parameters (no hand-tuned priors).

    Fits the four standard BKT parameters globally across `(student, skill)` sequences with a
    two-state HMM EM (Baum-Welch): hidden state = mastery, emission = answer correctness,
    transition = learning (no forgetting). Inference afterwards is the ordinary BKT update.
    """

    def __init__(self, n_iter: int = 40, tol: float = 1e-4, **kwargs):
        super().__init__(**kwargs)
        self._n_iter = n_iter
        self._tol = tol
        self.fit_log: list[dict] = []

    def fit(self, sequences: list[list[int]]) -> dict:
        """`sequences`: one list of 0/1 observations per (student, skill) pair."""
        p_init, p_learn, p_guess, p_slip = self.p_init, self.p_learn, self.p_guess, self.p_slip
        eps = 1e-9
        prev_params = None
        for iteration in range(self._n_iter):
            init_num = init_den = 0.0
            learn_num = learn_den = 0.0
            guess_num = guess_den = 0.0
            slip_num = slip_den = 0.0

            for obs in sequences:
                n = len(obs)
                if n == 0:
                    continue
                # forward
                alpha = [[0.0, 0.0] for _ in range(n)]
                alpha[0][0] = (1 - p_init) * (1 - p_guess if obs[0] == 0 else p_guess)
                alpha[0][1] = p_init * (p_slip if obs[0] == 0 else 1 - p_slip)
                for t in range(1, n):
                    emit0 = 1 - p_guess if obs[t] == 0 else p_guess
                    emit1 = p_slip if obs[t] == 0 else 1 - p_slip
                    alpha[t][0] = (alpha[t - 1][0] * (1 - p_learn) + alpha[t - 1][1] * 0.0) * emit0
                    alpha[t][1] = (alpha[t - 1][0] * p_learn + alpha[t - 1][1] * 1.0) * emit1
                    # normalize to avoid underflow
                    scale = alpha[t][0] + alpha[t][1]
                    if scale < eps:
                        alpha[t] = [1.0, 1.0]
                    else:
                        alpha[t][0] /= scale
                        alpha[t][1] /= scale
                # backward
                beta = [[1.0, 1.0] for _ in range(n)]
                for t in range(n - 2, -1, -1):
                    emit0 = 1 - p_guess if obs[t + 1] == 0 else p_guess
                    emit1 = p_slip if obs[t + 1] == 0 else 1 - p_slip
                    beta[t][1] = emit1 * beta[t + 1][1]
                    beta[t][0] = (1 - p_learn) * emit0 * beta[t + 1][0] + p_learn * emit1 * beta[t + 1][1]
                    norm = max(beta[t][0] + beta[t][1], eps)
                    beta[t][0] /= norm
                    beta[t][1] /= norm

                gamma = []
                for t in range(n):
                    g0 = alpha[t][0] * beta[t][0]
                    g1 = alpha[t][1] * beta[t][1]
                    s = g0 + g1
                    gamma.append((g0 / s if s > eps else 0.5, g1 / s if s > eps else 0.5))

                init_num += gamma[0][1]
                init_den += 1.0

                # Emission counts over every step (t = 0..n-1).
                for t in range(n):
                    if obs[t] == 1:
                        guess_num += gamma[t][0]
                    else:
                        slip_num += gamma[t][1]
                    guess_den += gamma[t][0]
                    slip_den += gamma[t][1]

                # Transition counts: three outgoing paths must share ONE normalizer, otherwise the
                # separately-normalized alpha/beta give xi an arbitrary scale and p_learn collapses.
                for t in range(n - 1):
                    emit0 = 1 - p_guess if obs[t + 1] == 0 else p_guess
                    emit1 = p_slip if obs[t + 1] == 0 else 1 - p_slip
                    stay_known = alpha[t][1] * emit1 * beta[t + 1][1]
                    stay_unknown = alpha[t][0] * (1 - p_learn) * emit0 * beta[t + 1][0]
                    become_known = alpha[t][0] * p_learn * emit1 * beta[t + 1][1]
                    denom = stay_known + stay_unknown + become_known
                    if denom > eps:
                        learn_num += become_known / denom
                        learn_den += (stay_unknown + become_known) / denom

            p_init = min(max(init_num / max(init_den, eps), 1e-3), 0.999)
            p_learn = min(max(learn_num / max(learn_den, eps), 1e-4), 0.999)
            p_guess = min(max(guess_num / max(guess_den, eps), 0.01), 0.6)
            p_slip = min(max(slip_num / max(slip_den, eps), 0.01), 0.6)

            self.fit_log.append(
                {"iter": iteration, "p_init": round(p_init, 4), "p_learn": round(p_learn, 4),
                 "p_guess": round(p_guess, 4), "p_slip": round(p_slip, 4)}
            )
            params = (p_init, p_learn, p_guess, p_slip)
            delta = 0.0 if prev_params is None else max(abs(a - b) for a, b in zip(params, prev_params))
            prev_params = params
            if iteration > 3 and delta < self._tol:
                break

        self.p_init, self.p_learn, self.p_guess, self.p_slip = p_init, p_learn, p_guess, p_slip
        self._knowledge = defaultdict(lambda: self.p_init)
        return {"p_init": p_init, "p_learn": p_learn, "p_guess": p_guess, "p_slip": p_slip}


class HybridKnowledgeTracer:
    """Cold-start aware tracer: BKT for short histories, DKT once enough interactions exist.

    Rationale: DKT has effectively no signal before ~5 interactions but beats BKT afterwards;
    BKT is stable from the very first observation.
    """

    def __init__(self, bkt: KnowledgeTracer | None = None, dkt=None, min_history: int = 5):
        self._bkt = bkt or KnowledgeTracer()
        self._dkt = dkt
        self._min_history = min_history
        self.last_source: str = "bkt"

    def predict(self, knowledge_point: str, history: list[tuple[str, bool]] | None = None) -> float:
        history = history or []
        if (
            self._dkt is not None
            and getattr(self._dkt, "is_trained", False)
            and len(history) >= self._min_history
        ):
            # OOV guard: DKT was trained on an English ASSISTments skill vocabulary. A Chinese
            # K12 knowledge point will never be in it; feeding it to the LSTM would silently
            # score skill index 0 (i.e. noise). Only in-vocabulary points get a DKT prediction.
            if knowledge_point in getattr(self._dkt, "skill_to_idx", {}):
                self.last_source = "dkt"
                return float(self._dkt.predict(knowledge_point, history))
            self.last_source = "bkt_oov_fallback"
        else:
            self.last_source = "bkt"
        return float(self._bkt.predict(knowledge_point))

    def update(self, knowledge_point: str, correct: bool) -> dict:
        # BKT state is always maintained: it is the fallback and the cold-start predictor.
        return self._bkt.update(knowledge_point, correct)

    def __getattr__(self, item):
        """Delegate mastery/history APIs to the BKT state so the tracer is a drop-in replacement."""
        bkt = self.__dict__.get("_bkt")
        if bkt is None:
            raise AttributeError(item)
        return getattr(bkt, item)


def build_tracer(dkt_path: str | None = None, min_history: int = 5):
    """Factory used by the online pipeline.

    Returns `HybridKnowledgeTracer` (BKT cold start -> DKT) when a trained DKT checkpoint is
    available, otherwise the plain BKT tracer. Never raises: a missing/broken checkpoint simply
    means BKT-only, so the service keeps serving.
    """
    import os
    from pathlib import Path

    path = dkt_path or os.getenv("KT_MODEL_PATH", "data/kt/dkt_model.pt")
    if not path or not Path(path).exists():
        return KnowledgeTracer()
    try:
        dkt = DeepKnowledgeTracer().load(path)
    except Exception:  # noqa: BLE001 - a bad checkpoint must not break startup
        return KnowledgeTracer()
    return HybridKnowledgeTracer(bkt=KnowledgeTracer(), dkt=dkt, min_history=min_history)
