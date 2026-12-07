import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.models.GPT import GPT


class GPTRequestParametersTest(unittest.TestCase):
    def setUp(self):
        sleep = patch("src.models.GPT.time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def make_model(self, name, extra_params=None):
        params = {
            "temperature": 0.1,
            "seed": 100,
            "gpus": [],
            "max_output_tokens": 300,
        }
        params.update(extra_params or {})
        config = {
            "model_info": {"provider": "gpt", "name": name},
            "params": params,
            "api_key_info": {"api_keys": ["unit-test-placeholder"], "api_key_use": 0},
        }
        with patch("src.models.GPT.OpenAI") as client, patch("src.models.Model.Model.initialize_seed"):
            model = GPT(config)
        self.client_kwargs = client.call_args.kwargs
        return model

    def test_gpt41_legacy_parameters_are_preserved(self):
        model = self.make_model("gpt-4.1-mini")
        request = model._chat_completion_kwargs(300)

        self.assertEqual(request["temperature"], 0.1)
        self.assertEqual(request["max_tokens"], 300)
        self.assertNotIn("max_completion_tokens", request)
        self.assertNotIn("reasoning_effort", request)

    def test_gpt5_default_completion_parameters_are_preserved(self):
        model = self.make_model("gpt-5-mini", {"reasoning_effort": "low"})
        request = model._chat_completion_kwargs(1024)

        self.assertEqual(request["temperature"], 0.1)
        self.assertEqual(request["max_completion_tokens"], 1024)
        self.assertEqual(request["reasoning_effort"], "low")
        self.assertNotIn("max_tokens", request)

    def test_luna_uses_verified_compatible_parameters(self):
        model = self.make_model(
            "gpt-6-luna",
            {"use_max_completion_tokens": True, "omit_temperature": True, "reasoning_effort": "low"},
        )
        request = model._chat_completion_kwargs(1024)

        self.assertEqual(request["model"], "gpt-6-luna")
        self.assertEqual(request["max_completion_tokens"], 1024)
        self.assertEqual(request["reasoning_effort"], "low")
        self.assertNotIn("max_tokens", request)
        self.assertNotIn("temperature", request)

    def test_luna_retry_uses_the_requested_token_budget(self):
        model = self.make_model(
            "gpt-6-luna", {"use_max_completion_tokens": True, "omit_temperature": True}
        )

        self.assertEqual(model._chat_completion_kwargs(2048)["max_completion_tokens"], 2048)

    def test_strict_failure_does_not_silently_become_a_benign_verdict(self):
        model = self.make_model("gpt-6-luna", {"raise_on_failure": True})
        model.client.chat.completions.create.side_effect = RuntimeError("mock API failure")

        with self.assertRaisesRegex(RuntimeError, "returned no usable response"):
            model.query("judge prompt")

    def test_failure_raises_by_default_instead_of_becoming_an_empty_answer(self):
        model = self.make_model("gpt-4.1-mini")
        model.client.chat.completions.create.side_effect = RuntimeError("mock API failure")

        with self.assertRaisesRegex(RuntimeError, "returned no usable response"):
            model.query("prompt")

    def test_explicit_legacy_failure_behavior_is_preserved(self):
        model = self.make_model("gpt-4.1-mini", {"raise_on_failure": False})
        model.client.chat.completions.create.side_effect = RuntimeError("mock API failure")

        self.assertEqual(model.query("prompt"), "")

    def test_request_retry_recovers_timeout_without_changing_prompt_or_token_limit(self):
        model = self.make_model("gpt-4.1-mini", {"request_retries": 2, "request_timeout": 120})
        completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="A"))])
        model.client.chat.completions.create.side_effect = [TimeoutError("request timed out"), completion]

        with patch("src.models.GPT.time.sleep") as sleep:
            self.assertEqual(model.query("unchanged prompt"), "A")

        requests = model.client.chat.completions.create.call_args_list
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0].kwargs, requests[1].kwargs)
        self.assertEqual(requests[1].kwargs["max_tokens"], 300)
        sleep.assert_called_once_with(1.0)

    def test_empty_responses_exhaust_retries_and_raise(self):
        model = self.make_model("gpt-4.1-mini", {"request_retries": 2})
        completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))])
        model.client.chat.completions.create.return_value = completion

        with patch("src.models.GPT.time.sleep"), self.assertRaisesRegex(RuntimeError, "after 3 attempts"):
            model.query("prompt")

        self.assertEqual(model.client.chat.completions.create.call_count, 3)

    def test_request_timeout_is_passed_to_sdk(self):
        self.make_model("gpt-4.1-mini", {"request_timeout": 120})

        self.assertEqual(self.client_kwargs["timeout"], 120)


if __name__ == "__main__":
    unittest.main()
