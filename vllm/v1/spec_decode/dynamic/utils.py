# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

DynamicSDSchedule = list[tuple[int, int, int]]


class AdaptiveMTP:
    """Adapt draft depth from the useful tokens produced at that depth.

    A partially accepted draft still saves target-model work. Tracking only
    fully accepted drafts makes those steps look like failures and can disable
    speculation for workloads whose second position is less predictable.
    """

    def __init__(self, maximum: int):
        self.maximum = maximum
        # Start with the cheapest speculative path and promote only after an
        # observed acceptance window justifies deeper draft and verification
        # work. Starting at the configured maximum makes MTP=2/3 pay its full
        # cost before the scheduler has any evidence that the extra positions
        # are useful.
        self.depth = min(maximum, 1)
        self.samples = 0
        self.drafted_tokens = 0
        self.accepted_tokens = 0
        self.cooldown = 0
        self.high_acceptance_windows = 0

    @staticmethod
    def _acceptance_thresholds(depth: int) -> tuple[int, int]:
        """Return the low and high useful-token ratios for this depth.

        A deeper draft has a larger marginal cost because it adds both a
        serial draft step and another target verification position. At depth
        one, the original 25% floor allows partially useful drafts to remain
        active. Deeper drafts need a 75% rate because each added position pays
        for another serial draft and target verification. Promotion requires
        two consecutive windows at 80% to avoid adapting upward to a short,
        unrepresentative warmup.
        """
        low = 25 if depth == 1 else 75
        return low, 80

    def choose(self, limit: int) -> int:
        if not limit:
            return 0
        if self.cooldown:
            self.cooldown -= 1
            return 0
        return min(limit, self.depth)

    def observe(self, drafted: int, accepted: int) -> None:
        # Ignore stale depths from pipelined steps and batch-limited drafts.
        if drafted != self.depth or self.cooldown:
            return
        if drafted <= 0 or accepted < 0:
            return
        self.samples += 1
        self.drafted_tokens += drafted
        self.accepted_tokens += min(accepted, drafted)
        if self.samples < 32:
            return
        low_threshold, high_threshold = self._acceptance_thresholds(self.depth)
        low_acceptance = (
            self.accepted_tokens * 100 <= self.drafted_tokens * low_threshold
        )
        high_acceptance = (
            self.accepted_tokens * 100 >= self.drafted_tokens * high_threshold
        )
        if low_acceptance:
            self.high_acceptance_windows = 0
            if self.depth == 1:
                self.cooldown = 64
            else:
                self.depth -= 1
        elif high_acceptance:
            if self.depth < self.maximum:
                self.high_acceptance_windows += 1
                if self.high_acceptance_windows == 2:
                    self.depth += 1
                    self.high_acceptance_windows = 0
            else:
                self.high_acceptance_windows = 0
        else:
            self.high_acceptance_windows = 0
        self.samples = self.drafted_tokens = self.accepted_tokens = 0
