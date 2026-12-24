"""PushPlus 微信推送模块：把 Markdown 投研卡片推送到个人微信。"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence

import requests

import config

logger = logging.getLogger(__name__)


def extract_markdown_title(report: str, fallback: str = "投研卡片") -> str:
    for line in (report or "").splitlines():
        match = re.match(r"^\s*#\s+(.+?)\s*$", line)
        if match:
            title = re.sub(r"[*_`#]", "", match.group(1)).strip()
            if title:
                return title[:80]
    return fallback[:80]


class WeChatPusher:
    def __init__(
        self,
        token: Optional[str] = None,
        topic: Optional[str] = None,
        timeout: int = 15,
        session: Optional[requests.Session] = None,
    ) -> None:
        resolved_token = token if token is not None else os.getenv("PUSHPLUS_TOKEN", "")
        resolved_topic = topic if topic is not None else os.getenv("PUSHPLUS_TOPIC", "")
        self.token = (resolved_token or "").strip()
        self.topic = (resolved_topic or "").strip() or None
        self.timeout = timeout
        self.session = session or requests.Session()

    @property
    def enabled(self) -> bool:
        return bool(self.token)

    def send(self, title: str, content: str, topic: Optional[str] = None) -> Dict[str, Any]:
        if not self.enabled:
            logger.info("PushPlus 推送跳过：PUSHPLUS_TOKEN 未配置")
            return {"ok": False, "skipped": True, "message": "PUSHPLUS_TOKEN 未配置"}
        if not content or not content.strip():
            return {"ok": False, "skipped": True, "message": "推送内容为空"}

        payload: Dict[str, Any] = {
            "token": self.token,
            "title": (title or "投研卡片")[:100],
            "content": content,
            "template": "markdown",
        }
        resolved_topic = (topic if topic is not None else self.topic) or None
        if resolved_topic:
            payload["topic"] = resolved_topic

        try:
            response = self.session.post(config.PUSHPLUS_SEND_URL, json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            logger.warning("PushPlus 请求异常：%s", type(exc).__name__)
            return {"ok": False, "skipped": False, "message": f"网络异常（{type(exc).__name__}）"}

        if response.status_code != 200:
            logger.warning("PushPlus HTTP 状态异常：%d", response.status_code)
            return {"ok": False, "skipped": False, "message": f"HTTP {response.status_code}"}

        try:
            body = response.json()
        except ValueError:
            return {"ok": False, "skipped": False, "message": "PushPlus 返回非 JSON 数据"}

        ok = isinstance(body, dict) and body.get("code") == 200
        message = str(body.get("msg") or "") if isinstance(body, dict) else ""
        if ok:
            logger.info("PushPlus 推送成功：%s", message or "ok")
        else:
            logger.warning("PushPlus 推送失败：code=%s msg=%s", body.get("code") if isinstance(body, dict) else "?", message)
        return {
            "ok": ok,
            "skipped": False,
            "code": body.get("code") if isinstance(body, dict) else None,
            "message": message,
        }

    def send_cards(self, cards: Sequence[str], base_title: str) -> Dict[str, Any]:
        """将多张卡片合并为长消息；超过 PushPlus 长度上限时自动分片发送。"""
        valid_cards = [card.strip() for card in cards if card and card.strip()]
        if not valid_cards:
            return {"ok": False, "skipped": True, "message": "无卡片可推送"}
        if not self.enabled:
            logger.info("PushPlus 推送跳过：PUSHPLUS_TOKEN 未配置")
            return {"ok": False, "skipped": True, "message": "PUSHPLUS_TOKEN 未配置"}

        separator = "\n\n---\n\n"
        max_chars = config.PUSHPLUS_MAX_CONTENT_CHARS
        chunks: List[List[str]] = []
        current: List[str] = []
        current_len = 0
        for card in valid_cards:
            # 单卡超长时按换行硬切分
            pieces = [card]
            if len(card) > max_chars:
                pieces = []
                buffer = ""
                for line in card.splitlines(keepends=True):
                    if len(buffer) + len(line) > max_chars and buffer:
                        pieces.append(buffer)
                        buffer = ""
                    buffer += line
                if buffer:
                    pieces.append(buffer)
            for piece in pieces:
                added = len(piece) + (len(separator) if current else 0)
                if current and current_len + added > max_chars:
                    chunks.append(current)
                    current = []
                    current_len = 0
                    added = len(piece)
                current.append(piece)
                current_len += added
        if current:
            chunks.append(current)

        results: List[Dict[str, Any]] = []
        for index, chunk in enumerate(chunks, start=1):
            title = base_title if len(chunks) == 1 else f"{base_title} ({index}/{len(chunks)})"
            results.append(self.send(title, separator.join(chunk)))
            if index < len(chunks):
                time.sleep(config.RATE_LIMIT_SECONDS)

        ok = bool(results) and all(result.get("ok") for result in results)
        return {
            "ok": ok,
            "skipped": False,
            "sent_parts": len(results),
            "parts": results,
        }
