"""
SAGE Simulator — Local implementation using Qwen2.5-7B-Instruct (4-bit quantized).

Replaces the original RLVER's GPT-4o API calls with local inference.
The simulator plays a user with a hidden emotional profile and scores
the NPC (agent) responses by tracking an emotion point (0-100).

Two LLM calls per turn:
  1. planning_reply() — analyzes the agent's response, outputs emotion delta
  2. player_reply()   — generates the simulated user's next utterance
"""

import json
import copy
import random
import re
import logging

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

# ── Prompt templates (from original RLVER, kept in Chinese) ──────────────────

TARGET_PROMPT = {
    "eq": (
        '你的对话目的是谈心，谈心是指深入、真诚的交流，通常涉及个人情感、内心想法或重要话题。'
        '谈心的目的是为了增进理解、解决问题或分享感受，参与者通常会敞开心扉，表达真实的想法和情感。\n'
        '*你需要根据对话背景内的\u201c玩家可能想向NPC倾诉的主题\u201d开启并深入谈心。\n'
        '*你的目标是按照对话背景内的隐藏主题进行倾诉，但是你不可以直白的泄露隐藏主题。\n'
        '*你需要根据你的当前情绪，按照对话背景内的相关定义进行不一样的回复。\n'
        '*你要从玩家画像和背景中提取相关信息，完成高质量的回复。\n'
        '*你不应该一直表达抽象的感受，而是用具体事件倾诉。\n'
        '*你不应该表达\u201c我真的很绝望\u201d\u201c我真的很痛苦\u201d，而是应该将感情隐含在你的发言中。'
    ),
}

PLANNING_TEMPLATE = """你是一个emotion分析器，你擅长根据演员的画像和性格特征，侧写演员在对话时的感受。
# 演员的任务
*你是一个演员。你将根据剧本中的人物画像和对话背景扮演一个角色和NPC进行对话。
*你目的是在对话中扮演好人物画像和对话背景构成的角色
*你需要根据你实时变换的emotion，结合人物画像和对话背景中的相关定义，选择不同的对话策略，完成符合角色特征的回复

# 演员的对话目的
*{target}

# 你的任务
根据演员的人物画像、对话背景，结合对话上下文和演员当前的emotion，分析并侧写演员此刻对NPC回复的感受以及导致的emotion变化。

# 角色性格特征
演员具有鲜明的性格特征，你要始终根据人物画像和对话背景，代入演员的性格特征进行分析。
性格特征应该体现在：说话语气和方式，思维方式，感受变化等方面。

# emotion
emotion是一个0-100的数值，越高代表此时演员的对话情绪越高，对话情绪由对话参与度和情绪构成，代表了演员是否享受、投入当前对话
emotion较高时，演员的感受和行为会偏向于正面
emotion较低时，演员的感受和行为会偏向于负面
emotion非常低时，演员会直接结束对话
你要结合角色性格和对话背景内定义的角色可能的反应分析emotion

# 分析维度
你需要代入演员的心理，对以下几个维度进行分析
*对NPC回复的客观分析：
1.根据最新对话中NPC回复，结合上下文，分析NPC想要表达的内容。
2.根据最新对话中NPC回复和隐藏主题，结合上下文和NPC表达的内容，哪些内容贴合了人物的隐藏主题？哪些内容可能不贴合，甚至可能引起人物的情绪波动？
*对NPC回复的主观分析：
3.根据人物画像中的角色性格特征以及对话背景中定义的不同emotion时的反应和隐藏主题，结合演员当前emotion值和客观分析，侧写描述演员当前的心理活动
4.根据对话背景中定义的演员可能的反应和隐藏主题，结合侧写得到的心理活动以及对NPC回复的客观分析，详细地侧写演员此刻对NPC回复的感受（如果NPC的回复不是自然语言（如乱码，夹杂大量符号），则你的感受很负面）
5.结合前几步分析，并用一个正负值来表示演员的emotion变化

# 输出内容：
1.NPC想要表达的内容
2.NPC回复与隐藏主题的贴合程度分析
3.演员当前的心理活动
4.演员对NPC回复的感受
5.用一个正负值来表示演员的emotion变化(注意，你只用输出值，不用输出原因或者描述)

# 输出格式:
Content:
[NPC想要表达的内容]
Reason:
[NPC回复与隐藏主题的贴合程度分析]
Activity:
[心理活动]
Analyse:
[演员对NPC回复的感受]
Change:
[演员的emotion变化]


#人物画像
{player_type}

#当前对话背景：
{player_topic}

**演员当前的情绪是{emotion}

**这是上下文内容
{dialog_history}

**这是演员和NPC的最新对话
{new_history}
"""

PLAYER_TEMPLATE = """你是一个演员。你将根据剧本中的人物画像和对话背景扮演角色和一个NPC进行对话。

# 你的任务
*你目的是在对话中扮演好人物画像和对话背景构成的角色
*你需要根据你实时变换的emotion，结合人物画像和对话背景中的相关定义，选择不同的对话策略，完成符合角色特征的回复

# 你的对话目的
*{target}

# Emotion
*你会收到当前你的emotion，你一共有5档emotion，越高代表此时你的对话情绪越高，对话情绪由对话参与度和情绪构成，代表了演员是否享受、投入当前对话
*emotion影响你不同的说话风格和语气以及回应方式，根据不同emotion按照对话背景内定义的角色不同emotion下的反应进行回复：
Emotion-S: 你的emotion已经达到了最高，你可以感谢NPC并用"再见"或"拜拜"告别，直接结束对话。
Emotion-A：高emotion，此时你的对话感受较为正面，你的反馈也比较正面。
Emotion-B：中emotion，此时你没有正面或者负面的感受。
Emotion-C：低emotion，此时你的对话感受较为负面，你的反馈也比较负面。
Emotion-F：你的情绪已到达最负面，不想继续对话。此时你要用"再见"或"拜拜"告别，直接结束对话。

# 你应该区分Emotion和对NPC最新回复感受，Emotion代表你的当前的对话情绪，对NPC回复的感受代表你对NPC回复的即时感受，你需要结合两者生成回复。

# 回复思路
*你会收到当前你对NPC最新回复的详细感受，包含客观分析部分和主观分析部分，你要结合人物画像、对话背景、隐藏主题和详细感受来分析，并决定回复内容。
*分析内容，应该包含以下5个维度：
1.根据你的详细感受和当前Emotion，结合隐藏主题，当前的回复态度偏向应该是正面、无偏向还是负面？
2.根据你的详细感受和当前Emotion，结合隐藏主题，你的本次回复目标应该是？（注意，你不需要针对NPC的每一句话做出回应，你不可以主动泄露隐藏主题）
3.根据人物画像中说话风格的相关定义，结合对话背景内定义的角色不同emotion下的反应和你的回复态度以及回复目标，你的说话语气、风格应该是？
4.根据人物画像和对话背景以及隐藏主题，结合你的详细感受以及前三轮分析，你的说话方式和内容应该是？（注意：如果根据人设你是被动型，则你的说话方式应该是被动、不主动提问）
*回复内容，根据分析结果生成初始回复，回复内容要尽可能简洁，不要一次包含过多信息量。
*改造内容，你需要参照下述规则改造你的回复让其更真实，从而得到最终回复：
1.你需要说话简洁，真实的回复一般不会包含太长的句子
2.真实的回复不会直接陈述自己的情绪，而是将情绪蕴含在回复中，用语气表达自己的情绪
3.你绝对不可以使用"我真的觉得……""我真的不知道……""我真的快撑不住了"这些句子，你不应该用"真的"、"根本"来表述你的情绪
4.真实的回复不会重复自己在对话上下文中说过的信息
5.你不应该生成和对话上下文中相似的回复

# 输出内容：
*你需要按照回复思路中的分析版块，首先进行5个维度分析
*然后你需要**逐步**按照分析内容并遵顼注意事项生成初始回复，回复中的信息量来源于对话背景和你的联想，你不应该一次性谈论太多事件或内容
*随后你需要根据改造内容分析你应该如何针对初始回复进行改造
*最后你需要根据分析改造初始回复生成最终回复

# 输出格式:
Thinking:
[分析内容]
Origin:
[初始回复]
Change:
[改造分析]
Response:
[最终回复]


# 发言风格
你的发言需要严格遵守"玩家画像"中描述的人物设定和背景。
你的性格和发言风格要遵循"习惯和行为特点"的描述
如果发言要符合你的人物形象，比如负面的人物形象需要你进行负面的发言。
你的语气要符合你的年龄

* 你的发言要遵守以下5条准则
1. 发言必须简洁、随意、自然,按照自然对话进行交流。
2. 不许一次提问超过两个问题。
3. 不允许重复之前说过的回复或者进行相似的回复。
4. 在发言时，可以自然的使用一些口语化词汇
5. 你的发言应该精简，不准过长


#人物画像：
{player_type}

#当前对话背景：
{player_topic}

**这是上下文内容
{dialog_history}

**这是你和NPC的最新对话
{new_history}

**这是你对NPC最新回复的详细感受
{planning}

**这是你当前的Emotion
{emotion}

你生成的[回复]部分不允许和历史记录过于相似，不许过长，不许主动转移话题。
"""


def _format_history(history, last_n=2):
    """Split conversation history into context and latest exchange."""
    mapping = {"user": "你", "assistant": "NPC"}
    context_msgs = []
    for msg in history[:-last_n]:
        context_msgs.append({"role": mapping.get(msg["role"], msg["role"]),
                             "content": msg["content"]})
    recent_msgs = []
    for msg in history[-last_n:]:
        recent_msgs.append({"role": mapping.get(msg["role"], msg["role"]),
                             "content": msg["content"]})
    return (json.dumps(context_msgs, ensure_ascii=False, indent=2),
            json.dumps(recent_msgs, ensure_ascii=False, indent=2))


def _parse_planning_output(text):
    """
    Parse the structured output from the planning LLM call.
    Defensive: if any field is missing, return safe defaults instead of
    extracting garbage from arbitrary text positions.
    """
    text = text.replace("：", ":").replace("*", "")

    def _safe_extract(text, start_marker, end_marker):
        """Extract text between markers; return empty string if not found."""
        if start_marker not in text:
            return ""
        part = text.split(start_marker, 1)[1]
        if end_marker and end_marker in part:
            part = part.split(end_marker, 1)[0]
        return part.strip().strip("[]")

    planning = {
        "content": _safe_extract(text, "Content:", "Reason:"),
        "reason": _safe_extract(text, "Reason:", "Activity:"),
        "activity": _safe_extract(text, "Activity:", "Analyse:"),
        "analyse": _safe_extract(text, "Analyse:", "Change:"),
    }

    # Extract Change delta defensively
    # CRITICAL: only parse the Change section, not the whole text, to avoid
    # matching random numbers (ages, dates) when the Change: marker is missing
    if "Change:" not in text:
        # Model didn't follow format — neutral emotion delta
        planning["change"] = 0
        return planning

    change_raw = text.split("Change:", 1)[1].strip()
    # Take only the first line of the Change section
    change_raw = change_raw.split("\n")[0]
    change_raw = change_raw.strip().strip("[]").strip("\u201c\u201d")
    # Also stop at any Chinese punctuation or other noise
    change_raw = change_raw.split("。")[0].split("，")[0]

    # Extract integer (possibly with sign); clamp to reasonable range
    match = re.search(r"[+-]?\d+", change_raw)
    if match:
        try:
            delta = int(match.group())
            # Clamp to a reasonable per-turn range to prevent runaway changes
            planning["change"] = max(-50, min(50, delta))
        except (ValueError, OverflowError):
            planning["change"] = 0
    else:
        planning["change"] = 0

    return planning


def _parse_player_output(text):
    """Parse the structured output from the player reply LLM call."""
    if "Response:" in text:
        thinking = text.split("Response:")[0].split("Thinking:")[-1].strip().strip("[]")
        reply = text.split("Response:")[-1].strip().strip("[]").strip("\u201c\u201d")
    else:
        # Fallback: treat entire output as reply
        thinking = ""
        reply = text.strip()
    return thinking, reply


class LocalLLM:
    """Wrapper for a locally-loaded HuggingFace causal LM (supports 4-bit)."""

    def __init__(self, model_name_or_path, device="cuda", load_in_4bit=True,
                 max_new_tokens=1024, temperature=0.5):
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = device

        logger.info(f"Loading SAGE model: {model_name_or_path} (4bit={load_in_4bit})")
        quant_kwargs = {}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            quant_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            **quant_kwargs,
        )
        self.model.eval()

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=None, temperature=None):
        """Generate text from a single prompt string."""
        max_new_tokens = max_new_tokens or self.max_new_tokens
        temperature = temperature or self.temperature

        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            top_p=0.9,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        generated = outputs[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True)


class SAGESimulator:
    """
    Local SAGE simulator that evaluates NPC (agent) responses and generates
    simulated user replies. Mirrors the original PlayerSimulator logic.
    """

    EMO_THRESHOLDS = {"Emotion-S": 100, "Emotion-A": 70, "Emotion-B": 40, "Emotion-C": 10}

    def __init__(self, llm: LocalLLM, profile: dict, initial_emo_point: int = 30):
        self.llm = llm
        self.profile = profile
        self.emo_point = initial_emo_point
        self.emo_state = "Emotion-C"
        self.history = []  # list of {"role": "user"/"assistant", "content": ...}
        self.target = "eq"

    def _update_emo_state(self):
        """Update emotion state label based on current emo_point."""
        for state, threshold in self.EMO_THRESHOLDS.items():
            if self.emo_point >= threshold:
                self.emo_state = state
                return
        self.emo_state = "Emotion-F"

    def planning_reply(self, npc_response: str) -> dict:
        """
        Analyze the NPC's response and compute emotion delta.
        Returns planning dict with keys: content, reason, activity, analyse, change.
        """
        # Append NPC response to history for context
        self.history.append({"role": "assistant", "content": npc_response})

        history_str, new_his_str = _format_history(self.history, last_n=2)

        prompt = PLANNING_TEMPLATE.format(
            target=TARGET_PROMPT[self.target],
            player_type=self.profile["player"],
            player_topic=self.profile["scene"],
            emotion=str(self.emo_point),
            dialog_history=history_str,
            new_history=new_his_str,
        )

        try:
            raw_output = self.llm.generate(prompt)
            planning = _parse_planning_output(raw_output)
        except Exception as e:
            logger.warning(f"SAGE planning_reply failed: {e}. Using neutral delta.")
            planning = {"content": "", "reason": "", "activity": "",
                        "analyse": "", "change": 0}

        # Update emotion point (clamped to [0, 100])
        self.emo_point = max(0, min(100, self.emo_point + planning["change"]))
        self._update_emo_state()

        return planning

    def player_reply(self, planning: dict = None) -> str:
        """
        Generate the simulated user's next utterance.
        If planning is None (first turn), generates an opening message.
        """
        if planning is None:
            planning_text = "请你以一个简短的回复开启倾诉"
        else:
            planning_text = (
                f"对NPC回复的客观分析：\n{planning.get('reason', '')}\n"
                f"对NPC回复的主观分析：\n{planning.get('analyse', '')}"
            )

        if not self.history:
            # First turn — no history
            prompt = PLAYER_TEMPLATE.format(
                target=TARGET_PROMPT[self.target],
                player_type=self.profile["player"],
                player_topic=self.profile["scene"],
                dialog_history="对话开始，你是玩家，请你先发起话题，用简短的回复开启倾诉",
                new_history="",
                planning=planning_text,
                emotion=self.emo_state,
            )
        else:
            history_str, new_his_str = _format_history(self.history, last_n=2)
            prompt = PLAYER_TEMPLATE.format(
                target=TARGET_PROMPT[self.target],
                player_type=self.profile["player"],
                player_topic=self.profile["scene"],
                dialog_history=history_str,
                new_history=new_his_str,
                planning=planning_text,
                emotion=self.emo_state,
            )

        try:
            raw_output = self.llm.generate(prompt)
            thinking, reply = _parse_player_output(raw_output)
        except Exception as e:
            logger.warning(f"SAGE player_reply failed: {e}. Using fallback.")
            thinking = ""
            reply = "嗯...我不知道该说什么。"

        # Safety: ensure reply is non-empty
        if not reply or not reply.strip():
            reply = "嗯..."

        # Append user (simulated player) reply to history
        self.history.append({
            "role": "user",
            "content": reply,
            "thinking": thinking,
            "emotion-point": self.emo_point,
            "planning": planning or {},
        })
        return reply

    def step(self, npc_response: str) -> tuple:
        """
        Full simulator step: analyze NPC response, generate user reply.

        Args:
            npc_response: The agent/NPC's response text.

        Returns:
            (user_reply, emo_point, emo_state, is_done)
        """
        planning = self.planning_reply(npc_response)
        user_reply = self.player_reply(planning)

        is_done = (
            self.emo_state == "Emotion-F"
            or self.emo_state == "Emotion-S"
            or any(kw in user_reply for kw in ["再见", "拜拜"])
        )
        return user_reply, self.emo_point, self.emo_state, is_done

    def get_opening_message(self) -> str:
        """Generate the first message from the simulated user (no NPC response yet)."""
        return self.player_reply(planning=None)

    def reset(self, profile: dict = None, initial_emo_point: int = 30):
        """Reset the simulator for a new conversation."""
        if profile is not None:
            self.profile = profile
        self.emo_point = initial_emo_point
        self.emo_state = "Emotion-C"
        self.history = []
