"""
Multi-Dimensional Reward Functions for RLVER.

Four reward components:
  R_emotion   — Terminal SAGE emotion score / 100 (from original RLVER)
  R_coherence — Dialogue relevance via multilingual NLI (Chinese-capable)
  R_empathy   — Chinese sentiment model + negation-aware keyword matching
  R_length    — Length penalty for too-short or too-long responses

All rewards are normalized to [0, 1] for commensurability (Approach B from plan).

Models used (all support Chinese):
  - NLI: MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
         Trained on XNLI (Chinese included) + 2.7M multilingual NLI pairs
  - Sentiment: IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment
         Chinese RoBERTa fine-tuned on 8 Chinese sentiment datasets (227K samples)
"""

import re
import logging
from dataclasses import dataclass

import torch
import numpy as np
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Reward Weight Configurations
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class RewardWeights:
    """Weights for the composite reward function."""
    alpha: float = 1.0    # R_emotion weight
    beta: float = 0.0     # R_coherence weight
    gamma: float = 0.0    # R_empathy weight
    delta: float = 0.0    # R_length weight

    @classmethod
    def baseline(cls):
        return cls(alpha=1.0, beta=0.0, gamma=0.0, delta=0.0)

    @classmethod
    def equal(cls):
        return cls(alpha=0.25, beta=0.25, gamma=0.25, delta=0.25)

    @classmethod
    def emotion_dominant(cls):
        return cls(alpha=0.5, beta=0.2, gamma=0.2, delta=0.1)

    @classmethod
    def best_of(cls):
        return cls(alpha=0.4, beta=0.4, gamma=0.1, delta=0.1)


# ═══════════════════════════════════════════════════════════════════════════════
# R_emotion: Terminal SAGE Emotion Score
# ═══════════════════════════════════════════════════════════════════════════════
# Computed externally by SAGE simulator (planning_reply → emo_point delta).
# Here we just normalize: r = max(0, eT) / 100
# This matches the original RLVER formula: rφ(x,y) = eT / 100

def compute_emotion_reward(emo_point: int) -> float:
    """Normalize SAGE terminal emotion point to [0, 1]."""
    return max(0.0, emo_point / 100.0)


# ═══════════════════════════════════════════════════════════════════════════════
# R_coherence: Dialogue Relevance via Multilingual NLI
# ═══════════════════════════════════════════════════════════════════════════════
#
# Model: MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
#   - Multilingual mDeBERTa trained on XNLI (15 languages including Chinese)
#     + multilingual-NLI-26lang-2mil7 dataset (2.7M pairs, 27 languages)
#   - Labels: 0=entailment, 1=neutral, 2=contradiction
#   - Size: ~560MB
#
# Formula: R_coherence = 1 - P(contradiction)
#
# Why 1-P(contradiction) instead of P(entailment):
#   In dialogue, the agent's response doesn't need to logically follow
#   from the user's statement. "那一定很难受" (that must be hard) to
#   "我男朋友离开了我" (my boyfriend left me) is coherent but NOT entailed.
#   What matters is that the response is NOT contradictory/irrelevant.
#
# References:
#   - Welleck et al. (2019) "Dialogue NLI" — NLI for dialogue consistency
#   - Dziri et al. (2019) — NLI for evaluating dialogue coherence

# Default: multilingual NLI model that supports Chinese
DEFAULT_NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"


class NLICoherenceScorer:
    """
    Computes dialogue coherence as 1 - P(contradiction) using
    a multilingual NLI model trained on Chinese (XNLI).
    """

    def __init__(self, model_name=DEFAULT_NLI_MODEL, device="cuda"):
        self.device = device
        logger.info(f"Loading multilingual NLI model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(device).eval()

        # Detect label ordering from model config
        # mDeBERTa-xnli: {0: entailment, 1: neutral, 2: contradiction}
        # cross-encoder: {0: contradiction, 1: entailment, 2: neutral}
        id2label = self.model.config.id2label
        self._contradiction_idx = None
        for idx, label in id2label.items():
            if "contradiction" in label.lower():
                self._contradiction_idx = int(idx)
                break
        if self._contradiction_idx is None:
            # Fallback: assume last label is contradiction
            self._contradiction_idx = self.model.config.num_labels - 1
            logger.warning(f"Could not find 'contradiction' label, "
                           f"using index {self._contradiction_idx}")
        logger.info(f"NLI labels: {id2label}, contradiction_idx={self._contradiction_idx}")

    @torch.no_grad()
    def score(self, user_message: str, agent_response: str) -> float:
        """
        Compute coherence = 1 - P(contradiction).
        Returns float in [0, 1]. Higher = more coherent.
        """
        inputs = self.tokenizer(
            user_message, agent_response,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        ).to(self.device)
        logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)
        p_contradiction = probs[0, self._contradiction_idx].item()
        return 1.0 - p_contradiction

    def score_batch(self, user_messages: list, agent_responses: list) -> list:
        """Score a batch of (user_message, agent_response) pairs."""
        inputs = self.tokenizer(
            user_messages, agent_responses,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        ).to(self.device)
        logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)
        p_contra = probs[:, self._contradiction_idx].tolist()
        return [1.0 - p for p in p_contra]


# ═══════════════════════════════════════════════════════════════════════════════
# R_empathy: Empathetic Response Detection (Chinese)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Two signals combined:
#   R_empathy = 0.6 * sentiment_score + 0.4 * marker_score
#
# Sentiment model: IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment
#   - Chinese RoBERTa (110M params) fine-tuned on 8 Chinese sentiment datasets
#   - 227,347 training samples from Chinese reviews, social media, etc.
#   - Outputs: Positive / Negative (binary classification)
#   - Size: ~440MB
#   - Why sentiment as empathy proxy: An empathetic response should have
#     positive/supportive sentiment (validation, encouragement). A dismissive
#     or hostile response would be negative sentiment.
#
# Keyword markers: Grounded in Davis (1983) Interpersonal Reactivity Index
#   - Affective empathy markers (shared feeling)
#   - Empathic concern markers (compassion)
#   - Cognitive empathy markers (perspective-taking)
#   - With negation awareness to avoid false positives

# Default: Chinese sentiment model
DEFAULT_SENTIMENT_MODEL = "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"

# ── Empathy markers with negation awareness ──
# Grouped by psychological empathy sub-type (Davis, 1983)

EMPATHY_MARKERS = {
    # Affective empathy — shared emotional experience
    "validation": [
        "理解你", "我理解", "明白你", "我明白", "懂你的", "能感受到",
        "可以想象", "换作是我", "很正常", "很自然", "难免会", "可以理解",
        "有道理", "说得对", "你说的对",
    ],
    # Empathic concern — expressed compassion
    "emotional_support": [
        "辛苦了", "不容易", "心疼你", "抱抱", "陪着你",
        "在你身边", "不是你的错", "别太自责", "会好起来", "慢慢来",
        "没关系", "别担心", "别着急", "不要怕",
    ],
    # Cognitive empathy — active listening
    "active_listening": [
        "然后呢", "后来呢", "怎么了", "具体说说", "能多说一些",
        "什么时候", "怎么想的", "感觉怎么样", "发生了什么", "是吗",
    ],
    # Perspective-taking
    "perspective_taking": [
        "站在你的立场", "设身处地", "如果是我", "换我的话",
        "你可能觉得", "你是不是觉得", "你会不会觉得",
    ],
    # Constructive suggestions
    "constructive": [
        "或许可以", "试试看", "有没有想过", "一个建议",
        "不妨", "考虑一下", "另一种方式", "有没有试过",
    ],
}

ALL_MARKERS = []
for group in EMPATHY_MARKERS.values():
    ALL_MARKERS.extend(group)

# Negation prefixes that flip empathy meaning
NEGATION_PREFIXES = ["不", "没", "别", "无法", "不能", "没有"]


def _marker_in_response(marker: str, response: str) -> bool:
    """Check if an empathy marker appears without negation."""
    idx = response.find(marker)
    if idx == -1:
        return False
    for neg in NEGATION_PREFIXES:
        neg_start = idx - len(neg)
        if neg_start >= 0 and response[neg_start:idx] == neg:
            return False
    return True


def compute_empathy_markers(response: str, max_markers: int = 5) -> float:
    """
    Count empathetic language markers with negation-awareness.
    Normalized to [0, 1] by capping at max_markers unique matches.
    """
    count = 0
    seen = set()
    for marker in ALL_MARKERS:
        if marker not in seen and _marker_in_response(marker, response):
            count += 1
            seen.add(marker)
    return min(count / max_markers, 1.0)


def compute_empathy_score_detailed(response: str) -> dict:
    """Per-category empathy marker counts for analysis."""
    result = {}
    for category, markers in EMPATHY_MARKERS.items():
        count = sum(1 for m in markers if _marker_in_response(m, response))
        result[category] = count
    result["total"] = sum(result.values())
    return result


class EmpathyScorer:
    """
    Combines Chinese sentiment classification with keyword-based
    empathy marker detection.

    Score = 0.6 * sentiment_score + 0.4 * marker_score

    Sentiment model: IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment
      - Chinese RoBERTa fine-tuned on 8 Chinese sentiment datasets
      - Binary: Positive (label 1) / Negative (label 0)
    """

    def __init__(self, model_name=DEFAULT_SENTIMENT_MODEL, device="cuda"):
        self.model = None
        self.tokenizer = None
        self.device = device

        try:
            logger.info(f"Loading Chinese sentiment model: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, use_safetensors=True)
            self.model.to(device).eval()

            # Detect label mapping
            id2label = self.model.config.id2label
            logger.info(f"Sentiment labels: {id2label}")

            # Find positive label index
            self._positive_idx = None
            for idx, label in id2label.items():
                if "positive" in label.lower() or "pos" in label.lower():
                    self._positive_idx = int(idx)
                    break
            # Erlangshen model: 0=Negative, 1=Positive
            if self._positive_idx is None:
                self._positive_idx = 1  # default assumption
                logger.info(f"Assuming positive_idx={self._positive_idx}")

            logger.info(f"Chinese sentiment model loaded, positive_idx={self._positive_idx}")
        except Exception as e:
            logger.warning(f"Could not load sentiment model: {e}")
            logger.warning("EmpathyScorer: using keyword-only mode")
            self.model = None

    @torch.no_grad()
    def _get_sentiment_score(self, text: str) -> float:
        """
        Get positive sentiment probability from the Chinese model.
        Returns float in [0, 1].
        """
        inputs = self.tokenizer(
            text[:512],
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        ).to(self.device)
        logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)
        return probs[0, self._positive_idx].item()

    def score(self, agent_response: str) -> float:
        """
        Compute empathy score in [0, 1].

        Combines:
          - Sentiment (0.6): P(positive) from Chinese sentiment model.
            Empathetic responses should have supportive/positive tone.
            Note: we don't fully penalize neutral/negative because
            empathetic acknowledgment ("这确实让人难过") can read as
            negative sentiment while being genuinely empathetic.
          - Markers (0.4): Presence of empathetic phrases.
        """
        marker_score = compute_empathy_markers(agent_response)

        if self.model is not None:
            try:
                p_positive = self._get_sentiment_score(agent_response)
                # Map P(positive) to sentiment score:
                #   High positive → supportive/encouraging → good empathy signal
                #   Low positive → could be dismissive OR could be empathetic
                #     acknowledgment of pain, so we don't penalize heavily
                # Score range: [0.3, 1.0] to avoid over-penalizing
                sentiment_score = 0.3 + 0.7 * p_positive
                empathy_score = 0.6 * sentiment_score + 0.4 * marker_score
            except Exception:
                empathy_score = marker_score
        else:
            empathy_score = marker_score

        return min(max(empathy_score, 0.0), 1.0)


# ═══════════════════════════════════════════════════════════════════════════════
# R_length: Response Length Penalty
# ═══════════════════════════════════════════════════════════════════════════════
# Piecewise linear penalty based on character count.
# Chinese text averages ~1.5-2 chars per word, so character count is appropriate.
#
# Thresholds:
#   - Too short (< 10 chars): likely empty/dismissive ("嗯", "好的")
#   - Sweet spot (10-200 chars): ~5-100 words, typical empathetic reply
#   - Too long (> 200 chars): wall of text
#
# Reference: Original RLVER system_prompt instructs "简洁、随意、自然"

def compute_length_penalty(response: str, target_min: int = 10,
                           target_max: int = 200) -> float:
    """
    Compute length-based reward in [0, 1].
    """
    length = len(response)
    if length < target_min:
        return length / target_min if target_min > 0 else 0.0
    elif length > target_max:
        return max(0.0, 1.0 - (length - target_max) / target_max)
    else:
        return 1.0


# ═══════════════════════════════════════════════════════════════════════════════
# Composite Reward
# ═══════════════════════════════════════════════════════════════════════════════

def compute_composite_reward(
    emo_point: int,
    user_message: str,
    agent_response: str,
    weights: RewardWeights,
    nli_scorer: NLICoherenceScorer = None,
    empathy_scorer: EmpathyScorer = None,
) -> tuple:
    """
    Compute the weighted composite reward for a single turn.
    """
    r_emotion = compute_emotion_reward(emo_point)

    if weights.beta > 0 and nli_scorer is not None:
        r_coherence = nli_scorer.score(user_message, agent_response)
    else:
        r_coherence = 0.0

    if weights.gamma > 0 and empathy_scorer is not None:
        r_empathy = empathy_scorer.score(agent_response)
    else:
        r_empathy = compute_empathy_markers(agent_response)

    r_length = compute_length_penalty(agent_response)

    total = (
        weights.alpha * r_emotion
        + weights.beta * r_coherence
        + weights.gamma * r_empathy
        + weights.delta * r_length
    )

    breakdown = {
        "r_emotion": r_emotion,
        "r_coherence": r_coherence,
        "r_empathy": r_empathy,
        "r_length": r_length,
        "total": total,
    }
    return total, breakdown