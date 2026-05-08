# RLVER Multi-Dimensional Reward: Complete Implementation Details

## Project Title
**"Beyond Scalar Emotions: Multi-Dimensional Reward Decomposition for Empathetic RL Agents on Compact LLMs"**

---
## RLVER-Rewards
Team Leader - Nrupendra - U23AI055 - Ph no-6304612647
Vidwath kumar -U23AI067
Tarun - U23AI063

---
## 1. Overview

This project extends the original RLVER (Reinforcement Learning with Verifiable Emotion Rewards) framework by decomposing the single scalar emotion reward into four interpretable sub-dimensions. We train a smaller model (Qwen2.5-1.5B-Instruct) using GRPO with LoRA on a single 25GB GPU.

### What We Changed From Original RLVER

| Aspect | Original RLVER | Our Implementation |
|---|---|---|
| Reward | Single scalar: `r = eT / 100` | Multi-dim: `R = alpha*R_emo + beta*R_coh + gamma*R_emp + delta*R_len` |
| Agent Model | Qwen2.5-7B-Instruct (full fine-tune) | Qwen2.5-1.5B-Instruct (LoRA) |
| SAGE Simulator | GPT-4o via API | Qwen2.5-7B-Instruct (local, 4-bit quantized) |
| RL Algorithm | PPO with GAE (via Verl + Ray, 32 GPUs) | GRPO (custom multi-turn trainer, single GPU) |
| Training Framework | Verl + Ray (multi-node distributed) | Custom MultiTurnGRPOTrainer (single-node) |
| GPU Requirement | 4x8 A100 (32 GPUs) | 1 GPU with 25GB VRAM |
| Conversation Turns | 8 turns per episode | 5 turns per episode |
| Data | Same `train_profile.jsonl` (500 profiles) | Same data, no new dataset created |

### What We Kept The Same

- Original RLVER data files: `train_profile.jsonl` (500 profiles), `test_profile.jsonl` (100 profiles)
- SAGE simulator logic: emotion analysis via `planning_reply()`, user simulation via `player_reply()`
- Chinese prompt templates for SAGE (identical to original)
- Emotion point system: starts at 30, range [0, 100], state transitions (Emotion-S/A/B/C/F)
- NPC system prompt for the agent (both think and no-think variants)
- For baseline experiment (alpha=1.0, beta=gamma=delta=0.0): reward reduces to exactly `r = eT / 100`, identical to original RLVER

---

## 2. Architecture

### 2.1 Models Loaded During Training

All models support Chinese. Total VRAM: ~17GB.

```
GPU Memory Layout (~17GB total):
+--------------------------------------------------+
| Qwen2.5-1.5B-Instruct + LoRA (training)  ~10-12GB |
|   - Base model weights (bf16):            ~3 GB   |
|   - LoRA adapters:                        ~0.1 GB |
|   - Optimizer states (AdamW):             ~0.5 GB |
|   - Activations + KV cache:              ~5-8 GB  |
+--------------------------------------------------+
| Qwen2.5-7B-Instruct (SAGE, 4-bit)        ~4 GB   |
|   - NF4 quantized weights                         |
|   - BF16 compute dtype                            |
+--------------------------------------------------+
| mDeBERTa-v3-base-xnli (NLI)              ~560 MB |
|   - Only loaded when beta > 0                      |
+--------------------------------------------------+
| Erlangshen-Roberta-110M (Sentiment)       ~440 MB |
|   - Only loaded when gamma > 0                     |
+--------------------------------------------------+
```

### 2.2 Model Details

| Model | HuggingFace ID | Purpose | Language | Why This Model |
|---|---|---|---|---|
| Agent (trained) | `Qwen/Qwen2.5-1.5B-Instruct` | NPC that generates empathetic responses | Chinese-native (Alibaba) | Smallest Qwen that fits 25GB with all other models; LoRA keeps trainable params small |
| SAGE Simulator | `Qwen/Qwen2.5-7B-Instruct` | Evaluates NPC responses (emotion scoring) + simulates user | Chinese-native (Alibaba) | Needs to do complex Chinese reasoning (emotion analysis); 4-bit quantization makes it fit |
| NLI (coherence) | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` | Measures if agent response contradicts user message | Chinese via XNLI (15 languages) + 2.7M multilingual NLI pairs | Only multilingual NLI model trained explicitly on Chinese NLI data (XNLI includes Chinese) |
| Sentiment (empathy) | `IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment` | Detects positive/supportive tone in agent responses | Chinese-specific | Fine-tuned on 8 Chinese sentiment datasets (227K samples); purpose-built for Chinese |

### 2.3 Why NOT These Models (Rejected Alternatives)

| Rejected Model | Why Rejected |
|---|---|
| `cross-encoder/nli-deberta-v3-base` | English-only (trained on SNLI + MultiNLI). Produces garbage scores on Chinese text. |
| `lxyuan/distilbert-base-multilingual-cased-sentiments-student` | Chinese support unverified. Only tested on English, Malay, Japanese. |
| DeepSeek-V3 (original SAGE) | 685B parameter MoE model. Cannot run on 25GB VRAM. No API budget. |
| GPT-4o (original SAGE) | Proprietary API. No budget for API calls. |

---

## 3. Data Pipeline

### 3.1 Original RLVER Data (Unchanged)

We use the exact same data files from the RLVER repository:

**`data/train_profile.jsonl`** (500 records):
```json
{
    "id": "6186ad54-5996-...",
    "player": "* Name: 王丽娜\n* Age: 29\n* Gender: Female\n...[persona description]...",
    "scene": "## Background Story\n...[emotional scenario, hidden topic, reaction definitions]...",
    "main_cha": "被动型",
    "cha_group": ["内向", "谦逊", "愤懑"],
    "task": "你想获得能真实帮助你解决当下困境的建议"
}
```

**`data/test_profile.jsonl`** (100 records) — same fields plus:
```json
{
    "first_talk": "最近有些事搞得我头大，张浩那个态度，真让我摸不着头脑。"
}
```

### 3.2 Opening Message Generation (One-Time Pre-processing)

Training profiles do NOT have `first_talk`. We need the simulated user's opening message to form the agent's prompt. We generate these once before training:

**Script**: `scripts/generate_openings.sh`
**Command**: `python -m src.train_grpo --config configs/baseline.yaml --generate_openings`

**Process**:
1. Load each of the 500 training profiles
2. Initialize a SAGESimulator with the profile
3. Call `sim.get_opening_message()` which runs `player_reply(planning=None)`
   - This prompts Qwen2.5-7B to role-play the user persona and generate an opening utterance
4. Save to `data/train_openings.jsonl`:
```json
{"id": "6186ad54-...", "opening": "最近工作上的事让我心烦，不知道该怎么办。"}
```

**Time**: ~2-4 hours for 500 profiles on single GPU.

### 3.3 Training Dataset Construction

File: `src/dataset.py`

For each profile, we construct a chat-format prompt:
```python
[
    {"role": "system", "content": "<NPC system prompt>"},
    {"role": "user", "content": "<opening message from 3.2>"}
]
```

The NPC system prompt (no-think mode):
```
你在和你的朋友聊天。你擅长通过高情商的回复使朋友的心情变好。

你回复的目标是让朋友心情变好，或者让朋友和你关系更亲近。

在回复时，你应该让对话保持亲切自然，有日常感。自然亲切的回复一般：
1. 简洁、随意、自然，使用日常的词或短语；语法使用随意。
2. 灵活使用语气词、口语化词汇。
```

The dataset is a HuggingFace `Dataset` with columns:
- `prompt`: list of chat messages (system + user)
- `profile_id`: UUID for looking up SAGE profile during reward
- `user_opening`: the opening message text
- `player`, `scene`, `main_cha`, `task`: profile metadata

---

## 4. Reward Functions — Detailed Implementation

### 4.1 Reward Formula

```
R = alpha * R_emotion + beta * R_coherence + gamma * R_empathy + delta * R_length
```

All sub-rewards are normalized to [0, 1] before weighting (Approach B: normalization-based commensurability).

For baseline (alpha=1, beta=gamma=delta=0): `R = eT / 100` — identical to original RLVER.

### 4.2 R_emotion — SAGE Terminal Emotion Score

**File**: `src/sage_simulator.py` (computation), `src/rewards.py` (normalization)

**Formula**: `R_emotion = max(0, eT) / 100`

Where `eT` is the terminal emotion point after all 5 turns of conversation.

**How eT is computed** (per turn):

1. The SAGE simulator's `planning_reply()` is called with:
   - The agent's latest response
   - The full conversation history
   - The user's persona (player field) and emotional scenario (scene field)
   - Current emotion point value

2. This constructs a Chinese prompt (~2000 chars) asking Qwen2.5-7B to:
   - Analyze what the NPC tried to express
   - Check if the response aligns with the user's hidden emotional topic
   - Describe the user's current psychological state
   - Describe the user's feeling about the NPC's response
   - Output a signed integer `Change` value (emotion delta)

3. The raw output is parsed:
   ```
   Content: [NPC wanted to express...]
   Reason: [alignment analysis...]
   Activity: [psychological state...]
   Analyse: [feeling about response...]
   Change: [+15]
   ```
   The `Change` integer is extracted via regex: `re.search(r"[+-]?\d+", change_raw)`

4. Emotion point is updated: `emo_point = clamp(emo_point + change, 0, 100)`

5. Emotion state is updated based on thresholds:
   - Emotion-S: >= 100 (maximum, conversation ends with goodbye)
   - Emotion-A: >= 70 (high, positive feedback)
   - Emotion-B: >= 40 (medium, neutral)
   - Emotion-C: >= 10 (low, negative feedback)
   - Emotion-F: < 10 (minimum, conversation ends with goodbye)

**Starting condition**: `emo_point = 30`, `emo_state = Emotion-C`

**Source**: Directly ported from original RLVER's `hard_player_simulator_dsv3.py`. The prompt templates are kept identical in Chinese.

---

### 4.3 R_coherence — NLI-Based Dialogue Relevance

**File**: `src/rewards.py`, class `NLICoherenceScorer`

**Formula**: `R_coherence = 1 - P(contradiction | user_message, agent_response)`

**Model**: `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`
- Multilingual mDeBERTa-v3-base
- Trained on XNLI (15 languages including Chinese) + multilingual-NLI-26lang-2mil7 (2.7M pairs, 27 languages)
- Labels: {0: entailment, 1: neutral, 2: contradiction}
- Size: ~560MB

**Why 1 - P(contradiction) instead of P(entailment)**:

In NLI, entailment means "the hypothesis logically follows from the premise." But in empathetic dialogue, the agent's response does NOT need to logically follow from the user's statement:

| User says | Agent responds | Entailment? | Contradictory? | Coherent? |
|---|---|---|---|---|
| "我男朋友离开了我" (My boyfriend left me) | "那一定很难受" (That must be hard) | NO | NO | YES |
| "我男朋友离开了我" | "你看起来很开心" (You look happy) | NO | YES | NO |
| "我男朋友离开了我" | "明天天气不错" (Nice weather tomorrow) | NO | NO | NO (irrelevant) |

P(entailment) would penalize the first example. 1 - P(contradiction) correctly scores it high.

**Implementation**:
```python
inputs = tokenizer(user_message, agent_response, return_tensors="pt", truncation=True, max_length=512)
logits = model(**inputs).logits
probs = softmax(logits, dim=-1)
contradiction_idx = 2  # auto-detected from model.config.id2label
R_coherence = 1.0 - probs[0, contradiction_idx]
```

**Label auto-detection**: The code reads `model.config.id2label` and searches for the label containing "contradiction" to find the correct index. This handles different label orderings across NLI models.

**References**:
- Welleck et al. (2019) "Dialogue NLI" — uses NLI for dialogue consistency
- Dziri et al. (2019) — NLI for evaluating dialogue coherence

---

### 4.4 R_empathy — Chinese Sentiment + Keyword Matching

**File**: `src/rewards.py`, class `EmpathyScorer`

**Formula**: `R_empathy = 0.6 * sentiment_score + 0.4 * marker_score`

#### Component 1: Chinese Sentiment Score (weight 0.6)

**Model**: `IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment`
- Chinese RoBERTa (110M parameters)
- Fine-tuned on 8 Chinese sentiment datasets (227,347 training samples)
- Binary classification: Positive (index 1) / Negative (index 0)
- Size: ~440MB

**Sentiment-to-score mapping**:
```python
p_positive = softmax(model(text).logits)[0, positive_idx]  # P(Positive)
sentiment_score = 0.3 + 0.7 * p_positive  # Range: [0.3, 1.0]
```

Why range [0.3, 1.0] instead of [0.0, 1.0]:
- An empathetic response acknowledging sadness ("这确实让人难过" — "That is indeed sad") may register as negative sentiment
- But this IS empathetic — acknowledging the user's pain
- So we don't fully penalize low positive sentiment
- Floor at 0.3 prevents negative sentiment from dominating the empathy score

**Why sentiment as empathy proxy**:
- An empathetic agent response should have supportive/positive tone (validation, encouragement)
- A dismissive or hostile response would have negative sentiment
- This isn't perfect (not all positive text is empathetic) but combined with keywords it's robust

#### Component 2: Keyword Marker Score (weight 0.4)

**50+ Chinese empathetic phrases** organized by psychological empathy dimensions from Davis (1983) Interpersonal Reactivity Index:

| Category | Examples | Psychological Basis |
|---|---|---|
| Validation (15 markers) | "理解你", "我明白", "能感受到", "可以理解" | Affective empathy — shared emotional experience |
| Emotional Support (14 markers) | "辛苦了", "不容易", "别担心", "会好起来" | Empathic concern — expressed compassion |
| Active Listening (10 markers) | "然后呢", "怎么了", "具体说说", "发生了什么" | Cognitive empathy — perspective-taking |
| Perspective Taking (7 markers) | "如果是我", "站在你的立场", "你可能觉得" | Cognitive empathy — role-taking |
| Constructive (8 markers) | "或许可以", "试试看", "考虑一下" | Empathic concern + helping behavior |

**Negation awareness**: The keyword matcher checks for negation prefixes before each match:
```python
NEGATION_PREFIXES = ["不", "没", "别", "无法", "不能", "没有"]

# "不理解你" (don't understand you) → does NOT match "理解你" (understand you)
# "我理解你" (I understand you) → DOES match "理解你"
```

Implementation:
```python
def _marker_in_response(marker, response):
    idx = response.find(marker)
    if idx == -1:
        return False
    for neg in NEGATION_PREFIXES:
        neg_start = idx - len(neg)
        if neg_start >= 0 and response[neg_start:idx] == neg:
            return False  # Negated — not a real empathy marker
    return True
```

**Marker score normalization**: Count unique matching markers, cap at 5, divide by 5:
```python
marker_score = min(unique_marker_count / 5, 1.0)  # Range: [0.0, 1.0]
```

**Fallback**: If the sentiment model fails to load (e.g., download issue), R_empathy falls back to keyword-only scoring.

---

### 4.5 R_length — Response Length Penalty

**File**: `src/rewards.py`, function `compute_length_penalty`

**Formula**: Piecewise linear function based on character count.

```
R_length = {
    len / 10          if len < 10     (linearly penalize too-short)
    1.0               if 10 <= len <= 200  (sweet spot, no penalty)
    1 - (len-200)/200 if len > 200    (linearly penalize too-long, floor at 0)
}
```

**Visual**:
```
R_length
1.0 |     _______________
    |    /               \
    |   /                 \
    |  /                   \
0.0 |_/                     \___
    0  10       200       400   (chars)
```

**Why character count (not word count)**:
- Chinese text has no spaces between words
- Chinese characters are denser than English (~1.5-2 chars per "word")
- Character count is the standard metric for Chinese text length

**Why these thresholds**:
- `< 10 chars`: Responses like "嗯" (2 chars), "好的" (2 chars), "知道了" (3 chars) are dismissive, not empathetic
- `10-200 chars`: Approximately 5-100 Chinese words. The original RLVER system prompt instructs "简洁、随意、自然" (concise, casual, natural)
- `> 200 chars`: Wall of text. Original RLVER player prompt says "你的发言应该精简，不准过长" (your speech should be concise, not too long)

**No model needed**: Pure mathematical function, zero VRAM cost.

---

## 5. Multi-Turn Reward Computation

### 5.1 How It Works

File: `src/train_grpo.py`, class `RewardManager`

Each reward computation runs a **5-turn conversation**. ALL turns use the **same policy model** (the one being trained with LoRA).

```
Turn 1:
  User opening (pre-generated) → Agent responds (GRPO completion from current policy)
  → SAGE evaluates response → emo_point updated → User replies

Turn 2:
  User reply → Agent responds (generated by current policy model via trainer.model)
  → SAGE evaluates → emo_point updated → User replies

Turn 3-5: Same as Turn 2

After all turns:
  R_emotion  = final emo_point / 100  (terminal value)
  R_coherence = average across all 5 turns
  R_empathy   = average across all 5 turns
  R_length    = average across all 5 turns
  R_total     = alpha*R_emo + beta*R_coh + gamma*R_emp + delta*R_len
```

### 5.2 Why ALL Turns Use The Same Policy

In TRL's GRPOTrainer:
1. The trainer generates completions from the current policy (model in eval mode)
2. Calls reward functions (model still available in eval mode)
3. Computes GRPO loss and updates model

During step 2, we can safely call `trainer.model.generate()` for turns 2-5. This is done via:

```python
# In main(), after trainer creation:
reward_manager.set_policy_model(trainer.model, tokenizer)

# In RewardManager.compute_reward(), for turns 2+:
agent_raw = self._generate_from_policy(conv_messages)  # uses trainer.model
```

This means:
- Turn 1: GRPO-generated completion (from current policy)
- Turns 2-5: Also from current policy (same model, same LoRA weights)
- As training progresses, ALL turns improve together
- VRAM: No extra model copy needed (saves ~3GB vs loading a separate base model)

### 5.3 Early Termination

The conversation can end before 5 turns if:
- `emo_state == "Emotion-S"` (maximum emotion reached)
- `emo_state == "Emotion-F"` (minimum emotion, user gives up)
- User's reply contains "再见" or "拜拜" (goodbye)

### 5.4 Per-Turn Flow Detail

```
For each turn t in [0, 1, 2, 3, 4]:

  1. Get agent response:
     if t == 0: use the GRPO completion (already generated by trainer)
     if t >= 1: generate from trainer.model (current policy)

  2. Strip <think>...</think> tags to get visible response

  3. Score the visible response:
     R_coherence[t] = NLI_scorer.score(last_user_msg, visible_response)
     R_empathy[t]   = EmpathyScorer.score(visible_response)
     R_length[t]    = length_penalty(visible_response)

  4. SAGE evaluates (2 LLM calls to Qwen2.5-7B):
     a. planning_reply(visible_response):
        - Analyzes response quality against user persona
        - Outputs emotion Change delta
        - Updates emo_point
     b. player_reply(planning):
        - Generates user's next utterance based on current emotion
        - Adds to conversation history

  5. Check termination conditions
```

---

## 6. Training Pipeline (GRPO)

### 6.1 Why GRPO Instead of PPO

| Aspect | PPO | GRPO |
|---|---|---|
| Critic model needed? | Yes (doubles VRAM) | No |
| VRAM for 1.5B model | ~20-24GB | ~10-12GB |
| Complexity | High (actor + critic + reference) | Lower (actor + reference only) |
| Framework | Verl + Ray (multi-node) | Custom loop (single-GPU) |
| RLVER support | Default in original code | Implemented in original code, flag: `algorithm.adv_estimator=grpo` |

GRPO computes advantages by normalizing rewards within a group of completions for the same prompt (no critic needed):
```
advantage_i = (reward_i - mean(rewards_group)) / std(rewards_group)
```

### 6.2 LoRA Configuration

```python
LoraConfig(
    r=16,                # Rank
    lora_alpha=32,       # Scaling factor (typically 2x rank)
    target_modules=[     # All linear layers in transformer blocks
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)
```

**Trainable parameters**: ~0.1GB out of ~3GB total (3.3% of model)

### 6.3 GRPO Training Configuration

```yaml
num_epochs: 1
batch_size: 2                    # profiles per step
gradient_accumulation: 8         # optimizer step every 8 steps
learning_rate: 1.0e-5
max_completion_length: 256       # max tokens per agent turn
num_generations: 4               # GRPO: 4 rollout conversations per profile
generation_temperature: 0.7      # sampling temperature for diversity
kl_coeff: 0.04                   # KL penalty vs reference (base model without LoRA)
clip_range: 0.2                  # PPO clipping range
reward_turns: 5                  # conversation turns per rollout
warmup_ratio: 0.05
max_grad_norm: 1.0
bf16: true
```

**Effective training**: 500 profiles x 1 epoch = 500 steps, optimizer updates every 8 steps = ~62 optimizer steps. Each step generates `batch_size * num_generations = 8` full conversations (each 5 turns), optimizing ALL agent tokens across ALL turns.

### 6.4 Training Flow (Custom Multi-Turn GRPO)

```
For each training step:
  1. Sample batch of 2 profiles from dataset
  2. For each profile, generate 4 full multi-turn conversations (rollouts):
     For each rollout:
       a. For each turn t = 1..5:
          - Generate agent response from CURRENT POLICY (all turns)
          - SAGE evaluates response → emotion delta
          - SAGE generates user reply
          - Score sub-rewards: coherence, empathy, length
       b. Collect token-level log probs for ALL agent response tokens
       c. Compute composite reward from terminal emo_point + sub-rewards
  3. GRPO advantage computation:
     - Group 4 rollouts by profile
     - advantage_i = (reward_i - mean) / std
  4. Compute reference log probs:
     - Disable LoRA adapters → base model
     - Forward pass on same sequences → reference log probs
     - Re-enable LoRA adapters
  5. Policy gradient over ALL agent tokens across ALL turns:
     - ratio = exp(new_log_prob - old_log_prob)
     - PPO clipped loss: -advantage * clip(ratio, 1-eps, 1+eps)
     - KL penalty: kl_coeff * (new_log_prob - ref_log_prob)
     - Loss is masked to ONLY include agent response tokens
  6. Gradient accumulation → optimizer step → log to wandb
```

**Key difference from TRL's GRPOTrainer**: TRL optimizes a single completion. Our custom loop optimizes ALL agent response tokens across ALL 5 turns of every rollout conversation. This matches the original RLVER's approach where the policy gradient covers all NPC responses.

**Reference model trick**: Instead of loading a separate reference model (~3GB), we disable LoRA adapters to get base model log probs, then re-enable them. Same result, zero extra VRAM.

---

## 7. Ablation Experiments

### 7.1 Four Configurations

| Experiment | alpha (R_emo) | beta (R_coh) | gamma (R_emp) | delta (R_len) | Purpose |
|---|---|---|---|---|---|
| **Baseline** | 1.0 | 0.0 | 0.0 | 0.0 | Reproduces original RLVER on 1.5B model. Control condition. |
| **Equal Weights** | 0.25 | 0.25 | 0.25 | 0.25 | Tests uniform contribution of all dimensions. |
| **Emotion-Dominant** | 0.5 | 0.2 | 0.2 | 0.1 | Keeps emotion as primary signal with auxiliary sub-rewards. |
| **Best-Of** | 0.4 | 0.4 | 0.1 | 0.1 | Hypothesis: coherence is the most valuable auxiliary signal. |

### 7.2 Control Variables (Same Across All Experiments)

- Same training data (500 profiles from `train_profile.jsonl`)
- Same test data (100 profiles from `test_profile.jsonl`)
- Same pre-generated opening messages
- Same base model (Qwen2.5-1.5B-Instruct)
- Same LoRA config (r=16, alpha=32, all linear layers)
- Same learning rate (1e-5), batch size (2), gradient accumulation (8)
- Same SAGE simulator (Qwen2.5-7B-Instruct 4-bit)
- Same number of training epochs (1)
- Same reward turns (5)
- Same random seed (42)

**Only the reward weights (alpha, beta, gamma, delta) change between experiments.**

### 7.3 Config Files

Each experiment has its own YAML config:
- `configs/baseline.yaml`
- `configs/equal_weights.yaml`
- `configs/emotion_dominant.yaml`
- `configs/best_of.yaml`

The only difference between them is the `reward:` section.

---

## 8. Evaluation

### 8.1 Two Evaluation Methods

File: `src/evaluate.py`

All evaluations use the **trained model** (base + LoRA merged) and compare against the **base model** (no training). No data is downloaded at runtime — the EmpatheticDialogues dataset is pre-cached via `scripts/download_models.sh`.

#### Method 1: SAGE Multi-Turn Evaluation

The primary evaluation. Runs full 5-turn conversations with the SAGE simulator on test profiles (which have pre-written `first_talk` openings). Uses **local data only** (`data/test_profile.jsonl`).

**Metrics**:
- `mean_emo_point`: Average terminal emotion score across conversations
- `std_emo_point`: Standard deviation
- `median_emo_point`: Median
- `success_rate`: Fraction of conversations reaching Emotion-A or higher (emo >= 70)
- `failure_rate`: Fraction reaching Emotion-F (emo <= 10)
- `mean_turns`: Average conversation length
- Per-response empathy detail breakdown

**Output**: Full conversations saved to `eval_results/<experiment>/sage_results.json`

#### Method 2: EmpatheticDialogues Benchmark

Standard English empathetic dialogue dataset (Rashkin et al., 2019). Tests cross-lingual empathy transfer. Dataset is **pre-cached locally** — no internet needed at runtime.

**Metrics**:
- Mean empathy markers (total and per-category)
- Mean response length
- Mean length score

**Note**: This dataset is in English. The Qwen model is bilingual, so this tests whether empathy training in Chinese transfers to English responses.

### 8.2 Evaluation Script

```bash
python -m src.evaluate \
    --config configs/baseline.yaml \
    --checkpoint outputs/baseline/final_model \
    --output_dir eval_results/baseline \
    --eval_all \
    --max_test_profiles 50 \
    --max_turns 5
```

The `run_evaluate.sh` SLURM script evaluates:
1. Base model (no training) — as reference
2. All 4 experiment checkpoints
3. Prints comparison summary

---

## 9. HPC Deployment

### 9.1 Setup Sequence

```bash
# Step 1: Create environment (login node)
bash scripts/setup_env.sh

# Step 2: Download all models (login node, needs internet)
bash scripts/download_models.sh

# Step 3: Generate opening messages (GPU node)
sbatch scripts/generate_openings.sh

# Step 4: Run experiments (GPU node, can run in parallel)
sbatch scripts/run_baseline.sh
sbatch scripts/run_equal_weights.sh
sbatch scripts/run_emotion_dominant.sh
sbatch scripts/run_best_of.sh

# Step 5: Evaluate all checkpoints (GPU node)
sbatch scripts/run_evaluate.sh
```

### 9.2 Offline Mode

All SLURM scripts set `HF_HUB_OFFLINE=1` so compute nodes (which often lack internet) load models from the local HuggingFace cache (`$HF_HOME`).

Models are downloaded once on the login node (Step 2) to a shared filesystem path.

### 9.3 SLURM Resource Requirements

```
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
```

Adjust `--partition=gpu` to match your HPC's GPU partition name.

### 9.4 Estimated Time Per Experiment

| Phase | Time |
|---|---|
| Opening generation (once) | ~2-4 hours |
| Training (per experiment) | ~6-10 hours |
| Evaluation (all 5 models) | ~12-20 hours |

Total for all 4 experiments + evaluation: ~2-3 days.

---

## 10. File Structure

```
rlver_multidim/
├── configs/
│   ├── baseline.yaml           # alpha=1.0, beta=gamma=delta=0.0
│   ├── equal_weights.yaml      # alpha=beta=gamma=delta=0.25
│   ├── emotion_dominant.yaml   # alpha=0.5, beta=0.2, gamma=0.2, delta=0.1
│   └── best_of.yaml           # alpha=0.4, beta=0.4, gamma=0.1, delta=0.1
├── src/
│   ├── __init__.py
│   ├── sage_simulator.py       # SAGESimulator + LocalLLM (427 lines)
│   │   ├── LocalLLM            - Wrapper for 4-bit quantized HF model
│   │   ├── SAGESimulator       - planning_reply() + player_reply() + step()
│   │   ├── PLANNING_TEMPLATE   - Chinese prompt for emotion analysis
│   │   └── PLAYER_TEMPLATE     - Chinese prompt for user simulation
│   ├── rewards.py              # All 4 reward functions (310 lines)
│   │   ├── compute_emotion_reward    - eT / 100
│   │   ├── NLICoherenceScorer        - 1 - P(contradiction) via mDeBERTa
│   │   ├── EmpathyScorer             - 0.6*sentiment + 0.4*keywords
│   │   ├── compute_length_penalty    - Piecewise linear
│   │   └── compute_composite_reward  - Weighted sum
│   ├── dataset.py              # Profile loading + prompt construction (159 lines)
│   │   ├── load_profiles             - Read JSONL
│   │   ├── prepare_training_dataset  - Build HF Dataset with chat prompts
│   │   └── generate_openings         - Pre-generate user opening messages
│   ├── train_grpo.py           # Custom multi-turn GRPO training
│   │   ├── MultiTurnGRPOTrainer      - Custom trainer (all turns in policy gradient)
│   │   │   ├── generate_rollout()    - Run 5-turn conversation, collect log probs
│   │   │   ├── train_step()          - GRPO advantage + PPO loss on all agent tokens
│   │   │   ├── _build_agent_mask()   - Identify agent tokens in conversation
│   │   │   └── _compute_log_probs()  - Token-level log probs (policy or reference)
│   │   └── main()                    - CLI entry point
│   └── evaluate.py             # Evaluation script
│       ├── evaluate_sage_multiturn        - Full conversation eval (local data)
│       └── evaluate_empathetic_dialogues  - ED benchmark (pre-cached dataset)
├── scripts/
│   ├── setup_env.sh            # Conda env creation
│   ├── download_models.sh      # Download all 4 models to cache
│   ├── generate_openings.sh    # SLURM: pre-generate user openings
│   ├── run_baseline.sh         # SLURM: experiment 1
│   ├── run_equal_weights.sh    # SLURM: experiment 2
│   ├── run_emotion_dominant.sh # SLURM: experiment 3
│   ├── run_best_of.sh          # SLURM: experiment 4
│   └── run_evaluate.sh         # SLURM: evaluate all checkpoints
└── requirements.txt            # Python dependencies
```

---

## 11. Key Design Decisions and Justifications

### 11.1 Multi-Turn GRPO — All Agent Turns in Policy Gradient

We implement a custom multi-turn GRPO training loop (not TRL's single-turn GRPOTrainer). This matches the original RLVER approach:

- **ALL agent response tokens across ALL 5 turns** are part of the policy gradient
- The loss is masked to only include agent tokens (system prompts, user messages are masked out)
- GRPO advantages are computed by generating N=4 full conversations per profile and normalizing rewards within each group
- The reference model for KL penalty is obtained by disabling LoRA adapters (zero extra VRAM)
- PPO-style clipping (epsilon=0.2) prevents large policy updates

**Why custom instead of TRL**: TRL's GRPOTrainer generates a single completion per prompt and optimizes only that. Multi-turn RL requires generating multiple agent responses within one episode (interleaved with SAGE simulator turns), collecting log probs for all of them, and computing a single outcome reward that is attributed to all agent tokens. TRL does not support this natively.

### 11.2 Bugs Found and Fixed During Code Review

A thorough code review was performed before HPC submission. All crash-causing and correctness bugs were fixed:

| Bug | Severity | Description | Fix |
|---|---|---|---|
| CPU/GPU device mismatch | **CRASH** | `_compute_log_probs()` used `input_ids[1:]` (CPU) for gather on GPU logits | Changed to `ids[0, 1:]` which is already on device |
| OOM from graph accumulation | **CRASH** | All rollout computation graphs held in memory before single `backward()` | Call `backward()` per rollout, accumulate scalar `.item()` only |
| Missing `import re` in evaluate.py | **CRASH** | `_parse_judge_scores()` uses `re.search()` but `re` was not imported | Added `import re` |
| Syntax error in sage_simulator.py | **CRASH** | Chinese quotation marks `"..."` inside Python `"..."` strings broke parsing | Switched to single-quote strings with `\u201c`/`\u201d` escapes |
| Tokenization misalignment in agent mask | **Correctness** | Incremental tokenization produces different BPE merges than full tokenization | Replaced with `offset_mapping` approach: tokenize once, use char-to-token mapping |
| KL penalty direction | **Correctness** | `(new_lp - ref_lp)` can be negative, rewarding divergence from reference | Replaced with low-variance KL estimator: `exp(ref-new) - (ref-new) - 1`, always >= 0 |
| No seed initialization | **Reproducibility** | `torch.manual_seed()` / `np.random.seed()` never called | Added full seed initialization in `main()` |
| Unused imports | **Cleanup** | `DataLoader`, `prepare_training_dataset`, `trl` no longer used | Removed |

### 11.3 Why Qwen2.5-7B as SAGE Instead of DeepSeek-V3 / GPT-4o

- No API budget
- DeepSeek-V3 is 685B params (cannot run locally)
- Qwen2.5-7B is the largest model that fits in remaining VRAM (4GB with 4-bit)
- Same model family as the agent (Qwen), minimizing tokenizer/prompt issues
- Professor approved using smaller models

**Limitation**: Qwen2.5-7B is less capable than GPT-4o for complex emotion analysis. The emotion deltas may be noisier. This is acknowledged in the paper.

### 11.4 Why These Specific Sub-Reward Dimensions

Grounded in multi-dimensional empathy models from psychology:

| Dimension | Psychological Basis | Citation |
|---|---|---|
| R_emotion | Affective empathy — does the user feel better? | Davis (1983) IRI — Empathic Concern subscale |
| R_coherence | Cognitive empathy — does the agent understand the situation? | Decety & Jackson (2004) — perspective-taking accuracy |
| R_empathy | Empathic concern — does the agent express compassion? | Batson (2011) — empathic concern markers |
| R_length | Response calibration — is the response appropriately sized? | Miller & Rollnick (2012) — motivational interviewing principle |

This decomposition directly addresses the OpenReview criticism that a single scalar reward "compresses the multi-faceted nature of empathetic dialogue."
