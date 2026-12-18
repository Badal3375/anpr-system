"""Multi-frame voting: collect many noisy OCR reads of one vehicle's plate and
decide on a final string via per-character weighted voting."""
from collections import defaultdict
from dataclasses import dataclass


@dataclass
class Consensus:
    text: str
    confidence: float   # mean OCR confidence of reads that took part
    agreement: float    # mean per-character share of the winning symbol (0..1)
    votes: int          # reads that took part (same length as winner)
    total_reads: int


class TrackVotes:
    def __init__(self, valid_bonus: float = 1.5):
        self.valid_bonus = valid_bonus
        self.reads: list[tuple[str, float, float]] = []   # (text, conf, weight)

    def add(self, text: str, conf: float, valid: bool = False) -> None:
        weight = conf * (self.valid_bonus if valid else 1.0)
        self.reads.append((text, conf, weight))

    def consensus(self) -> Consensus | None:
        if not self.reads:
            return None
        len_weight = defaultdict(float)
        for t, _, w in self.reads:
            len_weight[len(t)] += w
        length = max(len_weight, key=len_weight.get)
        group = [r for r in self.reads if len(r[0]) == length]

        chars, shares = [], []
        for i in range(length):
            tally = defaultdict(float)
            for t, _, w in group:
                tally[t[i]] += w
            total = sum(tally.values()) or 1.0
            best = max(tally, key=tally.get)
            chars.append(best)
            shares.append(tally[best] / total)

        conf = sum(c for _, c, _ in group) / len(group)
        return Consensus("".join(chars), conf, sum(shares) / length, len(group), len(self.reads))


class PlateVoter:
    """Decides when a TrackVotes is good enough to lock."""

    def __init__(self, min_votes=4, max_votes=12, lock_ratio=0.8, min_conf=0.6):
        self.min_votes, self.max_votes = min_votes, max_votes
        self.lock_ratio, self.min_conf = lock_ratio, min_conf

    def evaluate(self, tv: TrackVotes):
        """returns (status, consensus); status in {'pending','locked','failed'}"""
        cons = tv.consensus()
        if cons is None:
            return "pending", None
        good = cons.confidence >= self.min_conf
        if cons.votes >= self.min_votes and cons.agreement >= self.lock_ratio and good:
            return "locked", cons
        if cons.total_reads >= self.max_votes:
            return ("locked" if good and cons.agreement >= 0.6 else "failed"), cons
        return "pending", cons
