"""
Dataset preparation for RLVER multi-dimensional reward training.

Loads emotional profiles from RLVER's JSONL files and prepares them as
prompts for TRL's GRPOTrainer.

Each training sample = system prompt + user's opening message.
The agent (Qwen2.5-1.5B) generates a response, which is then scored.
"""

import json
import random
import logging
from pathlib import Path

from datasets import Dataset

logger = logging.getLogger(__name__)

# NPC system prompt (from original RLVER — "think then say" mode)
SYSTEM_PROMPT_THINK = (
    "你在和你的朋友聊天。你擅长通过高情商的回复使朋友的心情变好。\n"
    "在每次回复前，你都会先思考回复的方式和内容；在确定回复策略后，再输出回复。\n\n"
    "你回复的目标是让朋友心情变好，或者让朋友和你关系更亲近。\n\n"
    "在思考中，你需要考虑高情商的回复策略，策略可以包括回复逻辑和语言风格。\n"
    "你的思考部分必须用<think></think>包裹。\n\n"
    "在回复时，你应该让对话保持亲切自然，有日常感。\n\n"
    "你的回复格式：\n"
    "<think>\n你的思考\n</think>\n你的回复"
)

SYSTEM_PROMPT_NO_THINK = (
    "你在和你的朋友聊天。你擅长通过高情商的回复使朋友的心情变好。\n\n"
    "你回复的目标是让朋友心情变好，或者让朋友和你关系更亲近。\n\n"
    "在回复时，你应该让对话保持亲切自然，有日常感。自然亲切的回复一般：\n"
    "1. 简洁、随意、自然，使用日常的词或短语；语法使用随意。\n"
    "2. 灵活使用语气词、口语化词汇。"
)


def load_profiles(jsonl_path: str) -> list:
    """Load emotional profiles from a JSONL file."""
    profiles = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                profiles.append(json.loads(line))
    logger.info(f"Loaded {len(profiles)} profiles from {jsonl_path}")
    return profiles


def build_prompt_messages(profile: dict, user_opening: str,
                          use_think: bool = False) -> list:
    """
    Build a chat-format prompt for the agent.

    Args:
        profile: The emotional profile dict.
        user_opening: The simulated user's opening message.
        use_think: Whether to use the "think-then-say" system prompt.

    Returns:
        List of message dicts in chat format: [{"role": ..., "content": ...}, ...]
    """
    system = SYSTEM_PROMPT_THINK if use_think else SYSTEM_PROMPT_NO_THINK
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_opening},
    ]


def prepare_training_dataset(
    profile_path: str,
    openings_path: str = None,
    use_think: bool = False,
    seed: int = 42,
) -> Dataset:
    """
    Prepare the HuggingFace Dataset for GRPOTrainer.

    If openings_path is provided, loads pre-generated opening messages.
    Otherwise, uses `first_talk` field from profiles (test set) or
    a default opening.

    Args:
        profile_path: Path to train_profile.jsonl or test_profile.jsonl.
        openings_path: Path to pre-generated openings JSONL (optional).
        use_think: Whether to use think-then-say prompt.
        seed: Random seed.

    Returns:
        HuggingFace Dataset with "prompt" column (list of chat messages)
        and metadata columns.
    """
    random.seed(seed)
    profiles = load_profiles(profile_path)

    # Load pre-generated openings if available
    openings_map = {}
    if openings_path and Path(openings_path).exists():
        with open(openings_path, "r", encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                openings_map[entry["id"]] = entry["opening"]
        logger.info(f"Loaded {len(openings_map)} pre-generated openings")

    records = []
    for profile in profiles:
        pid = profile["id"]

        # Determine opening message
        if pid in openings_map:
            opening = openings_map[pid]
        elif "first_talk" in profile:
            opening = profile["first_talk"]
        else:
            # Will need to generate openings first — use placeholder
            opening = None

        if opening is None:
            continue

        messages = build_prompt_messages(profile, opening, use_think=use_think)
        records.append({
            "prompt": messages,
            "profile_id": pid,
            "player": profile["player"],
            "scene": profile["scene"],
            "main_cha": profile["main_cha"],
            "task": profile["task"],
            "user_opening": opening,
        })

    logger.info(f"Prepared {len(records)} training samples")
    return Dataset.from_list(records)


def generate_openings(profiles: list, sage_llm, output_path: str):
    """
    Pre-generate opening messages for all training profiles using SAGE simulator.
    This should be run once before training.

    Args:
        profiles: List of profile dicts from load_profiles().
        sage_llm: LocalLLM instance for SAGE simulator.
        output_path: Path to save the openings JSONL.
    """
    from .sage_simulator import SAGESimulator

    logger.info(f"Generating openings for {len(profiles)} profiles...")
    # Resume support: check which profiles already have openings
    existing_ids = set()
    if Path(output_path).exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        existing_ids.add(json.loads(line)["id"])
                    except Exception:
                        pass
        logger.info(f"Resuming: {len(existing_ids)} openings already generated")

    # Append mode so we don't truncate on resume
    with open(output_path, "a", encoding="utf-8") as f:
        for i, profile in enumerate(profiles):
            if profile["id"] in existing_ids:
                continue
            sim = SAGESimulator(sage_llm, profile)
            opening = sim.get_opening_message()
            entry = {"id": profile["id"], "opening": opening}
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()  # write to disk immediately so progress is visible
            if (i + 1) % 10 == 0:
                logger.info(f"  Generated {i + 1}/{len(profiles)} openings")
    logger.info(f"Saved openings to {output_path}")
