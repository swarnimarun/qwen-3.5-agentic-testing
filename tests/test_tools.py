#!/usr/bin/env python3
"""Tests for built-in tool behavior in server.py."""

from __future__ import annotations

import json
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch
from typing import Any

import server


class _FakeHTTPResponse:
    def __init__(self, payload: Any) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class ToolExecutorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.executor = server.ToolExecutor(enabled_tools={"search", "calculator"})

    def test_calculator_mul(self) -> None:
        result = self.executor.run("calculator", {"a": 69100000, "b": 2, "op": "mul"})
        self.assertEqual(result, "138200000")

    def test_calculator_accepts_formatted_numbers(self) -> None:
        result = self.executor.run("calculator", {"a": "69,100,000", "b": "2", "op": "mul"})
        self.assertEqual(result, "138200000")

    def test_calculator_invalid_numbers(self) -> None:
        result = self.executor.run("calculator", {"a": "nan", "b": 2, "op": "mul"})
        self.assertEqual(result, "calculator requires numeric 'a' and 'b'.")

    def test_calculator_division_by_zero(self) -> None:
        result = self.executor.run("calculator", {"a": 10, "b": 0, "op": "div"})
        self.assertEqual(result, "division by zero")

    def test_calculator_invalid_operator(self) -> None:
        result = self.executor.run("calculator", {"a": 1, "b": 2, "op": "pow"})
        self.assertEqual(result, "calculator 'op' must be one of: add, sub, mul, div.")

    def test_search_requires_query(self) -> None:
        result = self.executor.run("search", {"query": ""})
        self.assertEqual(result, "search requires a non-empty 'query'.")

    def test_search_uses_abstract_text(self) -> None:
        payload = {"AbstractText": "France has a population of about 68 million people."}

        def fake_urlopen(request: object, timeout: float = 0.0) -> _FakeHTTPResponse:
            self.assertIsInstance(request, server.Request)
            self.assertGreater(timeout, 0.0)
            return _FakeHTTPResponse(payload)

        with patch("server.urlopen", side_effect=fake_urlopen):
            result = self.executor.run("search", {"query": "population of France"})
        self.assertEqual(result, payload["AbstractText"])

    def test_search_uses_related_topics_fallback(self) -> None:
        payload = {
            "AbstractText": "",
            "RelatedTopics": [
                {"Topics": [{"Text": "France has a population estimated at 68 million."}]}
            ],
        }
        with patch("server.urlopen", return_value=_FakeHTTPResponse(payload)):
            result = self.executor.run("search", {"query": "population of France"})
        self.assertEqual(result, "France has a population estimated at 68 million.")

    def test_search_network_error(self) -> None:
        with patch("server.urlopen", side_effect=OSError("network down")):
            result = self.executor.run("search", {"query": "population of France"})
        self.assertIn("search failed:", result)

    def test_search_uses_wikipedia_fallback_when_duckduckgo_empty(self) -> None:
        ddg_payload = {"AbstractText": "", "RelatedTopics": []}
        wiki_search_payload = ["population of japan", ["Japan"], [], []]
        wiki_summary_payload = {"extract": "Japan has a population of over 120 million people."}

        def fake_urlopen(request: object, timeout: float = 0.0) -> _FakeHTTPResponse:
            self.assertIsInstance(request, server.Request)
            url = request.full_url
            if "api.duckduckgo.com" in url:
                return _FakeHTTPResponse(ddg_payload)
            if "w/api.php" in url and "opensearch" in url:
                return _FakeHTTPResponse(wiki_search_payload)
            if "api/rest_v1/page/summary" in url:
                return _FakeHTTPResponse(wiki_summary_payload)
            raise AssertionError(f"unexpected url: {url}")

        with patch("server.urlopen", side_effect=fake_urlopen):
            result = self.executor.run("search", {"query": "population of Japan"})
        self.assertIn("population", result.lower())

    def test_search_population_question_with_punctuation(self) -> None:
        restcountries_payload = [
            {
                "name": {"common": "France"},
                "population": 69081996,
            }
        ]

        def fake_urlopen(request: object, timeout: float = 0.0) -> _FakeHTTPResponse:
            self.assertIsInstance(request, server.Request)
            url = request.full_url
            if "restcountries.com/v3.1/name/France" in url:
                return _FakeHTTPResponse(restcountries_payload)
            raise AssertionError(f"unexpected url: {url}")

        with patch("server.urlopen", side_effect=fake_urlopen):
            result = self.executor.run("search", {"query": "What's the population of France?"})
        self.assertEqual(result, "France has a population of 69,081,996.")


class ToolPolicyInferenceTests(unittest.TestCase):
    def test_requires_search_for_fact_lookup(self) -> None:
        required = server.infer_required_tools_for_query(
            "What's the population of France?",
            {"search", "calculator"},
        )
        self.assertEqual(required, ["search"])

    def test_requires_calculator_for_numeric_compute(self) -> None:
        required = server.infer_required_tools_for_query(
            "What is 931 * 27?",
            {"search", "calculator"},
        )
        self.assertEqual(required, ["calculator"])

    def test_requires_search_then_calculator_for_mixed_query(self) -> None:
        required = server.infer_required_tools_for_query(
            "Find the population of France and multiply by 2.",
            {"search", "calculator"},
        )
        self.assertEqual(required, ["search", "calculator"])


class ToolLoopStabilityTests(unittest.TestCase):
    def test_clip_tool_output_for_model(self) -> None:
        text = "abcdefghijklmnopqrstuvwxyz"
        clipped = server.clip_tool_output_for_model(text, 10)
        self.assertIn("[truncated]", clipped)
        self.assertLessEqual(len(clipped), len(text) + 20)

    def test_tool_loop_fallback_on_followup_decode_error(self) -> None:
        class _Args:
            max_tool_rounds = 2
            max_tool_output_chars = 50

        class _State:
            args = _Args()
            llm = object()
            llm_lock = threading.Lock()

        tool_executor = server.ToolExecutor(enabled_tools={"search"})
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]

        calls = [
            ('{"tool_name":"search","arguments":{"query":"population of France"}}', {}),
            RuntimeError("llama_decode returned -1"),
        ]

        def fake_generate_reply(*args, **kwargs):  # type: ignore[no-untyped-def]
            item = calls.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        with patch("server.generate_reply", side_effect=fake_generate_reply), patch.object(
            tool_executor, "run", return_value="France population 67 million"
        ):
            answer, updated_messages, tool_trace, _ = server.run_assistant_with_tools(
                state=_State(),
                messages=messages,
                sampling=server.SamplingParams(
                    temperature=0.7,
                    top_p=0.9,
                    repeat_penalty=1.1,
                    max_tokens=64,
                ),
                tools_enabled=True,
                tool_executor=tool_executor,
                session_id="sess-test",
                latest_user_content="What is the population of France?",
            )

        self.assertIn("population", answer.lower())
        self.assertIn("67", answer)
        self.assertEqual(len(tool_trace), 1)
        self.assertTrue(updated_messages[-1]["role"] == "assistant")

    def test_build_decode_error_fallback_uses_search(self) -> None:
        executor = server.ToolExecutor(enabled_tools={"search"})
        with patch.object(executor, "run", return_value="France population 67 million"):
            answer, trace = server.build_decode_error_fallback(
                error_text="llama_decode returned -1",
                latest_user_content="What's the population of France?",
                tools_enabled=True,
                required_tool_order=["search"],
                tool_executor=executor,
                session_id="sess-test",
            )
        self.assertIn("population", answer.lower())
        self.assertIn("67", answer)
        self.assertEqual(len(trace), 1)

    def test_strip_tool_prompt_from_system_content(self) -> None:
        content = "You are helpful.\n\n[TOOL_MODE]\nTool rules"
        cleaned = server.strip_tool_prompt_from_system_content(content)
        self.assertEqual(cleaned, "You are helpful.")


class HandleCompletionFallbackTests(unittest.TestCase):
    def test_decode_error_returns_200_with_fallback(self) -> None:
        args = SimpleNamespace(
            system="You are helpful.",
            temperature=0.7,
            top_p=0.9,
            repeat_penalty=1.1,
            max_tokens=256,
            tools="search,calculator",
            tool_timeout=5.0,
            enable_tools=True,
            max_tool_rounds=2,
            max_tool_output_chars=800,
            max_history_messages=20,
        )
        state = SimpleNamespace(
            args=args,
            sessions={},
            sessions_lock=threading.Lock(),
            model_name="qwen3-gguf-local",
        )
        payload = {
            "session_id": "sess-regression",
            "input": "What's the population of France?",
            "tools_enabled": True,
        }

        with patch("server.run_assistant_with_tools", side_effect=RuntimeError("llama_decode returned -1")), patch.object(
            server.ToolExecutor, "run", return_value="France population 67 million"
        ):
            status, response = server.handle_chat_completion(state, payload)

        self.assertEqual(status, 200)
        self.assertIn("population", response["choices"][0]["message"]["content"].lower())
        self.assertEqual(response.get("session_id"), "sess-regression")


class ToolAnswerFormattingTests(unittest.TestCase):
    def test_compose_tool_based_answer_population(self) -> None:
        output = (
            "As of 1 January 2026, in Metropolitan France lived 66,792,845 people, "
            "while 2,289,151 lived in overseas France, for a total of 69,081,996 inhabitants "
            "in the French Republic."
        )
        answer = server.compose_tool_based_answer(
            "What is the population of France?",
            "search",
            output,
        )
        self.assertIn("69,081,996", answer)
        self.assertIn("as of 1 january 2026", answer.lower())


if __name__ == "__main__":
    unittest.main()
