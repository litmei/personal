#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AIME 2026 在线服务精度/性能评测脚本（支持并发，流式统计）。
https://www.modelscope.cn/datasets/evalscope/aime26/files

支持两种在线接口（--api）：

  - generate: 原生 ``/generate``，与 ``scripts/sglang/curl/curl_with_stream.py``
    一致，从 ``meta_info`` 读取接受长度等指标（默认）；
  - chat: OpenAI 兼容的 ``/v1/chat/completions``，会应用模型 chat template，
    可通过 --thinking 控制 Qwen4 的 enable_thinking（chat 模式默认 off），
    接受长度从扩展字段 ``sglext.spec_tokens_details`` 读取。

每条请求记录：

  - 接收长度 : ``meta_info["spec_accept_length"]``（投机解码平均接受长度，
               服务端未开启投机解码时为空）
  - TTFT     : 从发出请求到收到首个生成 token 的客户端耗时（秒）
  - TPOT     : (总耗时 - TTFT) / (completion_tokens - 1)（秒/token）
  - TPS      : completion_tokens / (总耗时 - TTFT)（token/秒，客户端视角）

最后统计正确率，并分别输出「结果正确」与「所有结果」的上述四项平均值。
支持每题独立采样多次（--num-samples），正确率按全部采样样本统计，
并额外输出「任一采样正确 / 全部采样正确」的题目数。
每条请求的完整输出与指标会写入 JSONL 文件，便于复核。

默认采样参数采用 Qwen4-35B-A3B 模型卡中「指令（非思考）模式」的推荐配置：
temperature=0.7、top_p=0.80、top_k=20、min_p=0.0、presence_penalty=1.5、
repetition_penalty=1.0（参见 https://modelscope.cn/models/Qwen/Qwen4-35B-A3B）。
可用下面的命令行参数逐项覆盖。

用法示例::

    python aime2026_eval.py
    python aime2026_eval.py --url http://127.0.0.1:8880/generate --limit 3
    python aime2026_eval.py --concurrency 8     # 并发 8 条请求
    python aime2026_eval.py --num-samples 3     # 每道题独立采样 3 次
    python aime2026_eval.py --prompt-suffix ""   # 不加作答格式提示，直接发送题目
    python aime2026_eval.py --temperature 1.0 --top-p 0.95 --presence-penalty 0.0
    python aime2026_eval.py --api chat --model qwen4-35b-a3b --thinking on
    python aime2026_eval.py --api chat --model qwen4-35b-a3b --thinking off

qwen4 thinking 模式，并发8，跑本地下载的aime25文件，输出结果到results.txt：

    python aime2026_eval.py --api chat --model qwen4-35b-a3b --thinking on -i aime25.jsonl -o results.txt \
      -n 3 --url http://127.0.0.1:8880/v1/chat/completions --max-new-tokens 30000 --concurrency 8 \
      --temperature 0.7 --top-p 0.8 --presence-penalty 1.5

注意：需要安装 ``requests``。
"""

import argparse
import json
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


DEFAULT_PROMPT_SUFFIX = (
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
)

DEFAULT_GENERATE_URL = "http://127.0.0.1:8880/generate"
DEFAULT_CHAT_URL = "http://127.0.0.1:8880/v1/chat/completions"

SCRIPT_DIR = Path(__file__).resolve().parent


# =========================
# 流式响应解析
# =========================
def iter_sse_lines(response):
    """把流式响应切成行，兼容 ``\\n`` 与 ``\\0`` 分隔以及跨 chunk 的 UTF-8。"""
    buffer = b""

    def iter_chunks():
        # iter_content(chunk_size=1024) 会等待凑满 1024 字节，
        # 小响应下要等到连接结束才返回，导致 TTFT 被严重高估；
        # 这里优先用 read1 获取「当前已到达」的数据。
        raw = getattr(response, "raw", None)
        read1 = getattr(raw, "read1", None)
        if callable(read1):
            while True:
                chunk = read1(1024, decode_content=True)
                if not chunk:
                    break
                yield chunk
        else:
            for chunk in response.iter_content(chunk_size=1):
                if chunk:
                    yield chunk

    for chunk in iter_chunks():
        buffer += chunk
        while True:
            idx_n = buffer.find(b"\n")
            idx_z = buffer.find(b"\0")
            if idx_n == -1 and idx_z == -1:
                break
            if idx_z == -1 or (idx_n != -1 and idx_n < idx_z):
                idx = idx_n
            else:
                idx = idx_z
            line = buffer[:idx]
            buffer = buffer[idx + 1 :]
            yield line.decode("utf-8", errors="replace")
    if buffer:
        yield buffer.decode("utf-8", errors="replace")


def strip_prompt(text, prompt, problem):
    """流式文本可能是「prompt + 生成结果」的累计值，也可能只是生成结果。"""
    if prompt and text.startswith(prompt):
        return text[len(prompt) :]
    if problem and text.startswith(problem):
        return text[len(problem) :]
    return text


# =========================
# 答案提取与判定
# =========================
def find_last_boxed(text):
    """返回最后一个 ``\\boxed{...}`` 花括号内的内容（支持嵌套花括号）。"""
    pos = text.rfind("\\boxed")
    while pos != -1:
        j = pos + len("\\boxed")
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "{":
            depth = 0
            for k in range(j, len(text)):
                ch = text[k]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return text[j + 1 : k]
        pos = text.rfind("\\boxed", 0, pos)
    return None


def normalize_number(raw):
    """把字符串转换为 int/float，便于与标准答案比较；失败返回 None。"""
    if raw is None:
        return None
    s = str(raw).strip().strip("$").strip()
    s = s.replace(",", "").replace(" ", "")
    s = s.rstrip(".")
    try:
        value = float(s)
    except ValueError:
        return None
    if value.is_integer():
        return int(value)
    return value


def last_number(text):
    if text is None:
        return None
    cleaned = text.replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not nums:
        return None
    return normalize_number(nums[-1])


def extract_answer(text):
    """从模型输出中提取最终答案，返回 (答案, 提取方式)。"""
    if not text:
        return None, "empty"

    boxed = find_last_boxed(text)
    if boxed is not None:
        value = last_number(boxed)
        if value is not None:
            return value, "boxed"

    patterns = (
        r"(?i)final\s+answer\s*(?:is|:|=)\s*([^\n]+)",
        r"(?i)\banswer\s*(?:is|:|=)\s*([^\n]+)",
        r"(?:最终)?答案(?:是|为|[:：])\s*([^\n]+)",
    )
    for pattern in patterns:
        matches = list(re.finditer(pattern, text))
        if matches:
            value = last_number(matches[-1].group(1))
            if value is not None:
                return value, "phrase"

    return last_number(text), "last-number"


def answers_equal(pred, gold):
    if pred is None or gold is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except (TypeError, ValueError):
        return str(pred).strip().lower() == str(gold).strip().lower()


# =========================
# 单条请求
# =========================
def build_sampling_params(args):
    """构造 SGLang /generate 的 sampling_params（Qwen4 推荐配置）。"""
    return {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
        "max_new_tokens": args.max_new_tokens,
    }


def ask_one(args, item, index, question_index, sample_index):
    problem = str(item.get("problem", "")).strip()
    gold = item.get("answer")
    prompt = problem + args.prompt_suffix

    record = {
        "index": index,
        "question_index": question_index,
        "sample_index": sample_index,
        "id": item.get("id"),
        "problem": problem,
        "prompt": prompt,
        "gold_answer": gold,
        "api": args.api,
        "model": args.model,
        "thinking": args.thinking if args.api == "chat" else None,
        "output_text": "",
        "reasoning_text": "",
        "pred_answer": None,
        "answer_source": None,
        "correct": False,
        "sampling_params": build_sampling_params(args),
        "prompt_tokens": None,
        "completion_tokens": None,
        "accept_length": None,
        "ttft": None,
        "tpot": None,
        "tps": None,
        "elapsed": None,
        "error": None,
    }

    payload = {
        "text": prompt,
        "sampling_params": build_sampling_params(args),
        "stream": True,
    }

    # 每个请求独立创建 Session，保证多线程并发调用时的线程安全
    session = requests.Session()
    start = time.perf_counter()
    ttft = None
    raw_text = ""
    last_meta = {}
    last_output_ids = []
    response = None

    try:
        response = session.post(
            args.url,
            headers={"Content-Type": "application/json"},
            json=payload,
            stream=True,
            timeout=(args.connect_timeout, args.timeout),
        )
        response.raise_for_status()

        for raw_line in iter_sse_lines(response):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("data:"):
                line = line[len("data:") :].strip()
            if line == "[DONE]":
                break

            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue

            now = time.perf_counter()

            if isinstance(data.get("meta_info"), dict):
                last_meta.update(data["meta_info"])
            if isinstance(data.get("output_ids"), list):
                last_output_ids = data["output_ids"]

            # sglang 的流式 text 一般是累计文本，这里同时兼容增量文本
            current = data.get("text", "")
            if isinstance(current, list):
                current = current[0] if current else ""
            if current:
                if raw_text == "":
                    raw_text = current
                elif current.startswith(raw_text):
                    raw_text = current
                elif raw_text.startswith(current):
                    pass
                else:
                    raw_text += current

            generated_now = strip_prompt(raw_text, prompt, problem)

            prompt_tokens = last_meta.get("prompt_tokens", 0) or 0
            completion_tokens = last_meta.get("completion_tokens", 0) or 0
            if completion_tokens > 0:
                generated = completion_tokens
            elif last_output_ids:
                generated = (
                    len(last_output_ids) - prompt_tokens
                    if prompt_tokens and len(last_output_ids) >= prompt_tokens
                    else len(last_output_ids)
                )
            else:
                generated = 0

            has_tokens = generated > 0 or len(generated_now) > 0
            if ttft is None and has_tokens:
                ttft = now - start

        elapsed = time.perf_counter() - start

        output_text = strip_prompt(raw_text, prompt, problem)
        prompt_tokens = int(last_meta.get("prompt_tokens", 0) or 0)
        completion_tokens = int(last_meta.get("completion_tokens", 0) or 0)
        if completion_tokens <= 0 and last_output_ids:
            completion_tokens = (
                len(last_output_ids) - prompt_tokens
                if prompt_tokens and len(last_output_ids) >= prompt_tokens
                else len(last_output_ids)
            )

        accept_length = None
        if last_meta.get("spec_accept_length") is not None:
            try:
                accept_length = float(last_meta["spec_accept_length"])
            except (TypeError, ValueError):
                accept_length = None

        tpot = None
        tps = None
        if ttft is not None and elapsed > ttft and completion_tokens > 0:
            decode_time = elapsed - ttft
            tps = completion_tokens / decode_time
            if completion_tokens > 1:
                tpot = decode_time / (completion_tokens - 1)

        pred, source = extract_answer(output_text)

        record.update(
            {
                "output_text": output_text,
                "pred_answer": pred,
                "answer_source": source,
                "correct": answers_equal(pred, gold),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "accept_length": accept_length,
                "ttft": ttft,
                "tpot": tpot,
                "tps": tps,
                "elapsed": elapsed,
            }
        )
    except KeyboardInterrupt:
        raise
    except Exception as exc:  # noqa: BLE001 - 保留单条失败，继续评测剩余题目
        record["elapsed"] = time.perf_counter() - start
        record["error"] = repr(exc)
    finally:
        if response is not None:
            response.close()
        session.close()

    return record


def openai_delta_text(value):
    """兼容 content/reasoning_content 为 str 或分段 list 的情况。"""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
        return "".join(parts)
    return ""


def build_chat_payload(args, prompt):
    """构造 /v1/chat/completions 请求体（含 Qwen4 采样与 thinking 配置）。"""
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": args.temperature,
        "top_p": args.top_p,
        "presence_penalty": args.presence_penalty,
        "max_tokens": args.max_new_tokens,
        # 以下为 SGLang / Qwen 侧的扩展参数
        "top_k": args.top_k,
        "min_p": args.min_p,
        "repetition_penalty": args.repetition_penalty,
    }
    if args.thinking in ("on", "off"):
        payload["chat_template_kwargs"] = {
            "enable_thinking": args.thinking == "on"
        }
    if args.return_spec_tokens_details:
        payload["return_spec_tokens_details"] = True
    return payload


def ask_one_chat(args, item, index, question_index, sample_index):
    """通过 OpenAI 兼容的 chat completions 接口发送一条请求。"""
    problem = str(item.get("problem", "")).strip()
    gold = item.get("answer")
    prompt = problem + args.prompt_suffix

    record = {
        "index": index,
        "question_index": question_index,
        "sample_index": sample_index,
        "id": item.get("id"),
        "problem": problem,
        "prompt": prompt,
        "gold_answer": gold,
        "api": args.api,
        "model": args.model,
        "thinking": args.thinking,
        "output_text": "",
        "reasoning_text": "",
        "pred_answer": None,
        "answer_source": None,
        "correct": False,
        "sampling_params": build_sampling_params(args),
        "prompt_tokens": None,
        "completion_tokens": None,
        "accept_length": None,
        "ttft": None,
        "tpot": None,
        "tps": None,
        "elapsed": None,
        "error": None,
    }

    payload = build_chat_payload(args, prompt)

    session = requests.Session()
    start = time.perf_counter()
    ttft = None
    answer_text = ""
    reasoning_text = ""
    last_usage = {}
    accept_length = None
    response = None

    try:
        response = session.post(
            args.url,
            headers={"Content-Type": "application/json"},
            json=payload,
            stream=True,
            timeout=(args.connect_timeout, args.timeout),
        )
        response.raise_for_status()

        for raw_line in iter_sse_lines(response):
            line = raw_line.strip()
            if not line or line.startswith(":"):
                continue
            if line.startswith("data:"):
                line = line[len("data:") :].strip()
            if line == "[DONE]":
                break

            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue

            if data.get("error"):
                raise RuntimeError(f"服务端返回错误: {data['error']}")

            now = time.perf_counter()

            usage = data.get("usage")
            if isinstance(usage, dict):
                last_usage.update(usage)

            # 接受率/接受长度：SGLang 扩展字段 sglext.spec_tokens_details
            sglext = data.get("sglext")
            if sglext is None and isinstance(data.get("metadata"), dict):
                sglext = data["metadata"].get("sglext")
            if isinstance(sglext, dict):
                details = sglext.get("spec_tokens_details")
                if isinstance(details, list):
                    details = details[0] if details else None
                if isinstance(details, dict):
                    try:
                        accept_length = float(details.get("spec_accept_length"))
                    except (TypeError, ValueError):
                        pass

            choices = data.get("choices")
            if not isinstance(choices, list):
                continue
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    # 兼容服务端未按 stream 返回、直接返回 message 的情况
                    delta = choice.get("message")
                if not isinstance(delta, dict):
                    continue

                content_piece = openai_delta_text(delta.get("content"))
                reasoning_piece = openai_delta_text(
                    delta.get("reasoning_content")
                )
                if not reasoning_piece:
                    reasoning_piece = openai_delta_text(delta.get("reasoning"))

                if content_piece:
                    answer_text += content_piece
                    if ttft is None:
                        ttft = now - start
                if reasoning_piece:
                    reasoning_text += reasoning_piece
                    if ttft is None:
                        ttft = now - start

        elapsed = time.perf_counter() - start
        prompt_tokens = int(last_usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(last_usage.get("completion_tokens", 0) or 0)

        tpot = None
        tps = None
        if (
            ttft is not None
            and elapsed > ttft
            and completion_tokens > 0
        ):
            decode_time = elapsed - ttft
            tps = completion_tokens / decode_time
            if completion_tokens > 1:
                tpot = decode_time / (completion_tokens - 1)

        pred, source = extract_answer(answer_text)
        record.update(
            {
                "output_text": answer_text,
                "reasoning_text": reasoning_text,
                "pred_answer": pred,
                "answer_source": source,
                "correct": answers_equal(pred, gold),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "accept_length": accept_length,
                "ttft": ttft,
                "tpot": tpot,
                "tps": tps,
                "elapsed": elapsed,
            }
        )
    except KeyboardInterrupt:
        raise
    except Exception as exc:  # noqa: BLE001 - 保留单条失败，继续评测剩余题目
        record["elapsed"] = time.perf_counter() - start
        record["error"] = repr(exc)
    finally:
        if response is not None:
            response.close()
        session.close()

    return record


def run_one(args, item, index, question_index, sample_index):
    if args.api == "chat":
        return ask_one_chat(args, item, index, question_index, sample_index)
    return ask_one(args, item, index, question_index, sample_index)


# =========================
# 统计与输出
# =========================
def average(records, key):
    values = [
        r[key]
        for r in records
        if isinstance(r.get(key), (int, float))
    ]
    return statistics.mean(values) if values else None


def fmt(value, spec=".2f", empty="N/A"):
    if value is None:
        return empty
    return format(value, spec)


def print_summary(results, num_samples=1):
    total = len(results)
    success = [r for r in results if r["error"] is None]
    failed = total - len(success)
    correct = [r for r in success if r["correct"]]

    accuracy = len(correct) / total * 100 if total else 0.0

    print()
    print("=" * 78)
    print("AIME 2026 在线服务评测汇总")
    print("=" * 78)
    print(
        f"总请求: {total} | 成功: {len(success)} | 失败: {failed} | "
        f"正确: {len(correct)} | 正确率: {accuracy:.2f}%"
    )
    if num_samples > 1:
        groups = {}
        for record in results:
            question_index = record.get("question_index", record["index"])
            groups.setdefault(question_index, []).append(record)
        complete = [
            records
            for records in groups.values()
            if len(records) == num_samples
        ]
        any_correct = sum(
            1 for records in complete if any(r["correct"] for r in records)
        )
        all_correct = sum(
            1 for records in complete if all(r["correct"] for r in records)
        )
        complete_count = len(complete)
        any_rate = any_correct / complete_count * 100 if complete_count else 0.0
        all_rate = all_correct / complete_count * 100 if complete_count else 0.0
        print(
            f"独立采样: 每题 {num_samples} 次 | 已采样题目: {len(groups)} | "
            f"完整采样题目: {complete_count}"
        )
        print(
            f"任一采样正确: {any_correct}/{complete_count} ({any_rate:.2f}%) | "
            f"全部采样正确: {all_correct}/{complete_count} ({all_rate:.2f}%)"
        )
    if failed:
        print("失败请求按错误计；指标平均值只统计成功且该指标可用的请求。")

    metrics = [
        ("接收长度", "accept_length", 1.0, "tokens", ".3f"),
        ("TTFT", "ttft", 1000.0, "ms", ".2f"),
        ("TPOT", "tpot", 1000.0, "ms", ".2f"),
        ("TPS", "tps", 1.0, "tok/s", ".2f"),
    ]

    print()
    header = f"{'指标':<12}{'结果正确时平均':>22}{'所有结果平均':>22}"
    print(header)
    print("-" * 78)
    for label, key, scale, unit, spec in metrics:
        correct_avg = average(correct, key)
        all_avg = average(success, key)
        correct_str = (
            f"{fmt(correct_avg * scale, spec)} {unit}"
            if correct_avg is not None
            else "N/A"
        )
        all_str = (
            f"{fmt(all_avg * scale, spec)} {unit}"
            if all_avg is not None
            else "N/A"
        )
        print(f"{label:<12}{correct_str:>22}{all_str:>22}")
    print("-" * 78)

    if all(r["accept_length"] is None for r in success):
        print(
            "说明: 服务端未返回 meta_info.spec_accept_length 或 "
            "sglext.spec_tokens_details，接收长度显示为 N/A"
            "（可能未开启投机解码，或 chat 模式未开启 "
            "--return-spec-tokens-details）。"
        )
    print(
        "指标定义: TTFT=请求发出到首个生成 token；"
        "TPOT=(总耗时-TTFT)/(输出 token 数-1)；"
        "TPS=输出 token 数/(总耗时-TTFT)。"
    )
    print("=" * 78)


def load_items(path, limit):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} JSON 解析失败: {exc}") from exc
            if "problem" not in item:
                raise ValueError(f"{path}:{line_no} 缺少 problem 字段")
            items.append(item)
    if limit and limit > 0:
        items = items[:limit]
    return items


def parse_args():
    parser = argparse.ArgumentParser(
        description="AIME 2026 在线服务精度/性能评测（支持并发流式请求）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        "-i",
        default=str(SCRIPT_DIR / "aime2026.jsonl"),
        help="题目 jsonl 路径，字段为 problem / answer / id",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=str(SCRIPT_DIR / "aime2026_results.jsonl"),
        help="逐条结果输出 jsonl 路径（会被覆盖）",
    )
    parser.add_argument(
        "--api",
        choices=("generate", "chat"),
        default=None,
        help="generate=原生 /generate；chat=OpenAI 兼容 /v1/chat/completions "
        "（支持 thinking）。未指定时：传了 --thinking on/off 则用 chat，否则用 generate",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="完整请求地址；未指定时 generate 用 "
        f"{DEFAULT_GENERATE_URL}，chat 用 {DEFAULT_CHAT_URL}",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="chat 模式的模型名；未指定时尝试从 /v1/models 自动获取第一个",
    )
    parser.add_argument(
        "--thinking",
        choices=("auto", "on", "off"),
        default=None,
        help="是否开启 thinking（仅 chat 模式）："
        "on=enable_thinking=true；off=enable_thinking=false；"
        "auto=不传 chat_template_kwargs（使用服务端/模板默认）。"
        "chat 模式未指定时默认 off；未指定 --api 但传了 --thinking on/off 会自动用 chat",
    )
    parser.add_argument(
        "--return-spec-tokens-details",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="chat 模式请求 sglext 中的接受率/接受长度（SGLang 扩展）",
    )
    parser.add_argument("--max-new-tokens", type=int, default=3000, help="最大输出长度")
    # 默认采样参数采用 Qwen4-35B-A3B 模型卡「指令（非思考）模式」推荐配置
    parser.add_argument("--temperature", type=float, default=0.7, help="采样温度")
    parser.add_argument("--top-p", type=float, default=0.80, help="top-p 采样阈值")
    parser.add_argument("--top-k", type=int, default=20, help="top-k 采样数量")
    parser.add_argument("--min-p", type=float, default=0.0, help="min-p 采样阈值")
    parser.add_argument(
        "--presence-penalty", type=float, default=1.5, help="presence penalty"
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="repetition penalty",
    )
    parser.add_argument(
        "--connect-timeout", type=float, default=5.0, help="建立连接超时（秒）"
    )
    parser.add_argument(
        "--timeout", type=float, default=600.0, help="单次读取无数据超时（秒）"
    )
    parser.add_argument(
        "--prompt-suffix",
        default=DEFAULT_PROMPT_SUFFIX,
        help="拼在题目后的提示词；传空字符串表示直接发送原题",
    )
    parser.add_argument("--limit", type=int, default=0, help="只评测前 N 题（0 表示全部）")
    parser.add_argument(
        "--num-samples",
        "-n",
        type=int,
        default=1,
        help="每道题独立采样的次数（多次时每次单独发送请求）",
    )
    parser.add_argument(
        "--concurrency",
        "-c",
        type=int,
        default=1,
        help="并发请求数（1 表示逐条发送）",
    )
    parser.add_argument(
        "--print-output", action="store_true", help="打印每条请求的生成文本"
    )
    parser.add_argument(
        "--output-chars",
        type=int,
        default=0,
        help="--print-output 时截断字符数（0 表示全文）",
    )
    return parser.parse_args()


def resolve_chat_model(args):
    """未指定 --model 时，尝试从 OpenAI 兼容的 /v1/models 获取。"""
    if args.model:
        return args.model

    base_url = args.url.split("?", 1)[0]
    suffix = "/chat/completions"
    if base_url.endswith(suffix):
        models_url = base_url[: -len(suffix)] + "/models"
    else:
        models_url = base_url.rstrip("/") + "/models"

    try:
        response = requests.get(
            models_url,
            timeout=(args.connect_timeout, 10.0),
        )
        response.raise_for_status()
        body = response.json()
        models = body.get("data") if isinstance(body, dict) else None
        if isinstance(models, list) and models:
            first = models[0]
            if isinstance(first, dict) and first.get("id"):
                print(f"未指定 --model，自动使用服务端模型: {first['id']}")
                return first["id"]
    except Exception as exc:  # noqa: BLE001 - 自动发现失败时给出明确提示
        print(f"自动查询 /v1/models 失败: {exc}", file=sys.stderr)

    print(
        "chat 模式需要通过 --model 指定模型名称（自动查询 /v1/models 未取得模型）。",
        file=sys.stderr,
    )
    return None


def report_record(record, done, total, args):
    status = "正确" if record["correct"] else "错误"
    if record["error"] is not None:
        print(
            f"[{done:>3}/{total}] id={record['id']} "
            f"q={record['question_index']} s={record['sample_index']} 失败 | "
            f"{record['error']}",
            flush=True,
        )
        return

    print(
        f"[{done:>3}/{total}] id={record['id']} "
        f"q={record['question_index']} s={record['sample_index']} {status} | "
        f"pred={record['pred_answer']} gold={record['gold_answer']} | "
        f"接收长度={fmt(record['accept_length'], '.3f')} | "
        f"输出tokens={record['completion_tokens']} | "
        f"TTFT={fmt(record['ttft'] * 1000 if record['ttft'] is not None else None)}ms | "
        f"TPOT={fmt(record['tpot'] * 1000 if record['tpot'] is not None else None)}ms | "
        f"TPS={fmt(record['tps'])} | "
        f"耗时={fmt(record['elapsed'], '.2f')}s",
        flush=True,
    )

    if args.print_output:
        text = record["output_text"]
        if args.output_chars > 0:
            text = (
                text[: args.output_chars] + "..."
                if len(text) > args.output_chars
                else text
            )
        print(f"    output: {text}", flush=True)


def main():
    args = parse_args()
    if args.concurrency < 1:
        print("--concurrency 必须 >= 1", file=sys.stderr)
        return 2
    if args.num_samples < 1:
        print("--num-samples 必须 >= 1", file=sys.stderr)
        return 2
    if args.api is None:
        args.api = "chat" if args.thinking is not None else "generate"
    if args.api == "chat":
        if args.thinking is None:
            args.thinking = "off"
    else:
        if args.thinking is not None:
            print(
                "--thinking 仅支持 --api chat（chat completions 才会应用 "
                "chat_template_kwargs）。",
                file=sys.stderr,
            )
            return 2
        args.thinking = "auto"

    if args.url is None:
        args.url = (
            DEFAULT_CHAT_URL if args.api == "chat" else DEFAULT_GENERATE_URL
        )
    if args.api == "chat":
        args.model = resolve_chat_model(args)
        if not args.model:
            return 2

    items = load_items(args.input, args.limit)
    if not items:
        print("没有可评测的题目。")
        return 1

    # 每道题生成 num_samples 个独立请求任务
    tasks = []
    global_index = 0
    for question_index, item in enumerate(items, 1):
        for sample_index in range(1, args.num_samples + 1):
            global_index += 1
            tasks.append((item, global_index, question_index, sample_index))
    total_requests = len(tasks)

    print(f"题目文件: {args.input}")
    print(f"结果文件: {args.output}")
    print(
        f"接口: {args.api} | 目标服务: {args.url} | "
        f"题目数: {len(items)} | 每题采样: {args.num_samples} | "
        f"总请求: {total_requests} | concurrency={args.concurrency}"
    )
    if args.api == "chat":
        print(
            f"模型: {args.model} | thinking={args.thinking} | "
            f"return_spec_tokens_details={args.return_spec_tokens_details}"
        )
    print(
        f"采样参数: temperature={args.temperature} | top_p={args.top_p} | "
        f"top_k={args.top_k} | min_p={args.min_p} | "
        f"presence_penalty={args.presence_penalty} | "
        f"repetition_penalty={args.repetition_penalty} | "
        f"max_new_tokens={args.max_new_tokens}"
    )
    print("=" * 78)

    results = []
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    executor = None
    futures = []

    with open(output_path, "w", encoding="utf-8") as out:

        def save(record):
            results.append(record)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            report_record(record, len(results), total_requests, args)

        try:
            if args.concurrency == 1:
                for item, index, question_index, sample_index in tasks:
                    save(
                        run_one(
                            args, item, index, question_index, sample_index
                        )
                    )
            else:
                executor = ThreadPoolExecutor(max_workers=args.concurrency)
                futures = [
                    executor.submit(
                        run_one, args, item, index, question_index, sample_index
                    )
                    for item, index, question_index, sample_index in tasks
                ]
                for future in as_completed(futures):
                    save(future.result())
        except KeyboardInterrupt:
            print(
                "\n检测到 Ctrl+C，已取消排队请求；以下为已完成部分的统计。",
                file=sys.stderr,
            )
        finally:
            if executor is not None:
                for future in futures:
                    future.cancel()
                executor.shutdown(wait=False, cancel_futures=True)

    # 并发时结果按完成顺序落盘，这里按题目顺序、采样顺序重写一遍
    with open(output_path, "w", encoding="utf-8") as out:
        for record in sorted(
            results, key=lambda r: (r["question_index"], r["sample_index"])
        ):
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print_summary(results, args.num_samples)
    print(f"逐条结果已写入: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
