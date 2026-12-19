"""Inference backend abstraction for NetSathi v2.0.

NetSathi v2.0 — Develop and design: Shiboshree Roy

Three backends, selected honestly (the label in every diagnosis/dashboard
says which one actually answered — never a fake "model" claim):

1. ``gguf-llama-cpp``   — GGUF file via llama-cpp-python, if the package is
                          installed AND the file exists (both lazy-checked).
2. ``pytorch-bundle``   — from-scratch model bundle in model/ (checkpoint
                          dir), if torch is installed AND the bundle loads.
                          model/ is developed in parallel, so this code is
                          duck-typed: it tries model.generate
                          (load_bundle/generate_text), then model.inference,
                          then model.export, tolerating several signatures.
3. ``rules``            — keyword rule engine (always available, stdlib).

Preference "auto" (default): GGUF first, then PyTorch bundle, then rules.
Preference "gguf"/"pytorch": that backend if usable, else rules with
source="rules-fallback" and backend_detail explaining exactly why.
Preference "rules": rules only, source="rules".

Nothing here imports torch / llama_cpp / model at module import time, so the
agent runs fine with none of them present.
"""

from __future__ import annotations

import os
import re
import sys

try:
    from . import FAULTS
    from .playbook import PLAYBOOK
except ImportError:  # run as a loose module
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from agent import FAULTS
    from agent.playbook import PLAYBOOK

__all__ = ["InferenceEngine", "get_engine", "parse_model_output",
           "default_checkpoint_dir", "default_gguf_path"]

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


_WEIGHT_SUFFIXES = (".pt", ".pth", ".safetensors", ".bin")


def _has_weight_files(directory: str) -> bool:
    """True only if real checkpoint weights exist (an empty checkpoints/
    or checkpoints/smoke/ placeholder must not claim a model exists)."""
    try:
        for name in os.listdir(directory):
            path = os.path.join(directory, name)
            if os.path.isfile(path) and name.lower().endswith(
                    _WEIGHT_SUFFIXES):
                return True
            if os.path.isdir(path):
                try:
                    if any(n.lower().endswith(_WEIGHT_SUFFIXES)
                           for n in os.listdir(path)
                           if os.path.isfile(os.path.join(path, n))):
                        return True
                except OSError:
                    continue
    except OSError:
        return False
    return False


def default_checkpoint_dir() -> str | None:
    env = os.environ.get("NETSATHI_CHECKPOINT") \
        or os.environ.get("NETSATHI_CHECKPOINT_DIR")
    if env:
        return env
    for candidate in (os.path.join(_PROJECT_ROOT, "checkpoints", "kaggle"),
                      os.path.join(_PROJECT_ROOT, "model", "checkpoint"),
                      os.path.join(_PROJECT_ROOT, "checkpoints"),
                      os.path.join(_PROJECT_ROOT, "checkpoint")):
        if os.path.isdir(candidate) and _has_weight_files(candidate):
            return candidate
    return None


def default_gguf_path() -> str | None:
    env = os.environ.get("NETSATHI_GGUF_PATH")
    if env:
        return env
    for directory in (os.path.join(_PROJECT_ROOT, "checkpoints"),
                      os.path.join(_PROJECT_ROOT, "model"),
                      _PROJECT_ROOT):
        if os.path.isdir(directory):
            for name in sorted(os.listdir(directory)):
                if name.lower().endswith(".gguf"):
                    return os.path.join(directory, name)
    return None


def parse_model_output(raw: str) -> dict | None:
    """Parse FAULT:/ROOT_CAUSE:/FIX:/VERIFY: model output. None if the
    FAULT line is missing or not a known slug (caller falls back to rules)."""
    fault, fix, root_cause, verify, section = None, [], "", "", None
    for line in (raw or "").splitlines():
        stripped = line.strip()
        upper = stripped.upper()
        if upper.startswith("FAULT:"):
            candidate = stripped.split(":", 1)[1].strip().strip("`'\" ").lower()
            candidate = candidate.replace(" ", "_").replace("-", "_")
            if candidate in FAULTS:
                fault = candidate
            section = None
        elif upper.startswith(("ROOT_CAUSE:", "ROOT CAUSE:")):
            root_cause = stripped.split(":", 1)[1].strip()
            section = None
        elif upper.startswith("FIX:"):
            section = "fix"
            rest = stripped.split(":", 1)[1].strip()
            if rest:
                fix.append(rest.strip("`"))
        elif upper.startswith("VERIFY:"):
            verify = stripped.split(":", 1)[1].strip()
            section = None
        elif upper.startswith("EXPLANATION:"):
            section = None
        elif section == "fix" and stripped:
            fix.append(re.sub(r"^[-*\d.)\s]+", "", stripped).strip("`"))
    if fault is None:
        return None
    return {"fault": fault, "confidence": 0.75, "root_cause": root_cause,
            "fix": [f for f in fix if f], "verify": verify}


def _enrich(parsed: dict, backend: str, detail: str) -> dict:
    """Fill missing root_cause/fix/verify from the rule table + playbook."""
    try:
        from .diagnosis import RULES
    except Exception:
        RULES = {}
    rule = RULES.get(parsed["fault"], {})
    return {
        "fault": parsed["fault"],
        "confidence": parsed.get("confidence", 0.75),
        "root_cause": parsed.get("root_cause") or rule.get("root_cause", ""),
        "fix": parsed.get("fix") or
               [a["command"] for a in PLAYBOOK.get(parsed["fault"], [])],
        "verify": parsed.get("verify") or rule.get("verify", ""),
        "source": "model",
        "backend": backend,
        "backend_detail": detail,
    }


class _RulesBackend:
    name = "rules"

    def __init__(self, reason: str = "rule engine selected"):
        self.detail = reason

    def diagnose(self, text: str) -> dict:
        from .diagnosis import diagnose_rules
        result = diagnose_rules(text)
        result["backend"] = self.name
        result["backend_detail"] = self.detail
        return result


class _PyTorchBackend:
    name = "pytorch-bundle"

    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = checkpoint_dir
        self.detail = f"PyTorch bundle at {checkpoint_dir}"
        self._bundle = None
        self._generate = None
        self._load_error: str | None = None

    def _load(self) -> bool:
        if self._bundle is not None:
            return True
        if self._load_error:
            return False
        try:
            import torch  # noqa: F401  (lazy; absence = honest fallback)
        except Exception as exc:
            self._load_error = f"torch is not installed ({exc})"
            return False
        if _PROJECT_ROOT not in sys.path:
            sys.path.insert(0, _PROJECT_ROOT)
        errors = []
        for module_name in ("model.generate", "model.inference",
                            "model.export"):
            try:
                module = __import__(module_name, fromlist=["*"])
            except Exception as exc:
                errors.append(f"{module_name}: {exc}")
                continue
            load_bundle = getattr(module, "load_bundle", None)
            generate = (getattr(module, "generate_text", None)
                        or getattr(module, "generate", None)
                        or getattr(module, "diagnose", None))
            if generate is None:
                errors.append(f"{module_name}: no generate function")
                continue
            try:
                self._bundle = load_bundle(self.checkpoint_dir) \
                    if load_bundle else self.checkpoint_dir
            except Exception as exc:
                errors.append(f"{module_name}.load_bundle: {exc}")
                continue
            self._generate = generate
            self.detail = (f"PyTorch bundle at {self.checkpoint_dir} "
                           f"via {module_name}")
            return True
        self._load_error = "model bundle could not be loaded (" + \
            "; ".join(errors) + ")"
        return False

    def diagnose(self, text: str) -> dict | None:
        if not self._load():
            return None
        bundle, generate = self._bundle, self._generate
        attempts = []
        if isinstance(bundle, (tuple, list)) and len(bundle) >= 2:
            attempts.append(lambda: generate(bundle[0], bundle[1], text))
        attempts += [lambda: generate(bundle, text),
                     lambda: generate(text, bundle),
                     lambda: generate(text)]
        raw = None
        for attempt in attempts:
            try:
                raw = attempt()
                break
            except TypeError:
                continue
        if isinstance(raw, dict):
            if raw.get("fault") in FAULTS:  # already-structured diagnosis
                return _enrich({"fault": raw["fault"],
                                "confidence": raw.get("confidence", 0.75),
                                "root_cause": raw.get("root_cause", ""),
                                "fix": raw.get("fix", []),
                                "verify": raw.get("verify", "")},
                               self.name, self.detail)
            raw = raw.get("text") or raw.get("output") or str(raw)
        parsed = parse_model_output(str(raw or ""))
        return _enrich(parsed, self.name, self.detail) if parsed else None


class _GGUFBackend:
    name = "gguf-llama-cpp"

    def __init__(self, gguf_path: str):
        self.gguf_path = gguf_path
        self.detail = f"GGUF model at {gguf_path} via llama-cpp-python"
        self._llm = None
        self._load_error: str | None = None

    def _load(self) -> bool:
        if self._llm is not None:
            return True
        if self._load_error:
            return False
        try:
            from llama_cpp import Llama  # lazy, optional
        except Exception as exc:
            self._load_error = f"llama-cpp-python is not installed ({exc})"
            return False
        try:
            self._llm = Llama(model_path=self.gguf_path, n_ctx=2048,
                              verbose=False)
        except Exception as exc:
            self._load_error = f"GGUF model failed to load: {exc}"
            return False
        return True

    def diagnose(self, text: str) -> dict | None:
        if not self._load():
            return None
        prompt = (f"INPUT: {text}\nOUTPUT:\nFAULT:")
        try:
            out = self._llm(prompt, max_tokens=512, temperature=0.2,
                            stop=["\nINPUT:"])
        except Exception:
            return None
        if isinstance(out, dict):
            choices = out.get("choices") or [{}]
            raw = choices[0].get("text", "")
        else:
            raw = str(out)
        parsed = parse_model_output("FAULT:" + raw) \
            or parse_model_output(raw)
        return _enrich(parsed, self.name, self.detail) if parsed else None


class InferenceEngine:
    """Picks a backend per preference; diagnose() always returns a result
    with honest `source` + `backend` + `backend_detail` labels."""

    def __init__(self, checkpoint_dir: str | None = None,
                 gguf_path: str | None = None, preference: str = "auto"):
        self.preference = (preference or "auto").lower()
        self.checkpoint_dir = checkpoint_dir \
            if checkpoint_dir is not None else default_checkpoint_dir()
        self.gguf_path = gguf_path \
            if gguf_path is not None else default_gguf_path()
        self._candidates: list = []
        self._selection_notes: list[str] = []
        self._build_candidates()

    def _build_candidates(self) -> None:
        pref = self.preference
        if pref == "rules":
            self._candidates = [_RulesBackend("rules forced by config")]
            return
        order = ["gguf", "pytorch"] if pref == "auto" else [pref]
        for kind in order:
            if kind == "gguf":
                if self.gguf_path and os.path.isfile(self.gguf_path):
                    self._candidates.append(_GGUFBackend(self.gguf_path))
                else:
                    self._selection_notes.append(
                        "no GGUF file found"
                        + (f" at {self.gguf_path}" if self.gguf_path else ""))
            elif kind == "pytorch":
                if self.checkpoint_dir and os.path.isdir(self.checkpoint_dir) \
                        and _has_weight_files(self.checkpoint_dir):
                    self._candidates.append(
                        _PyTorchBackend(self.checkpoint_dir))
                elif self.checkpoint_dir and os.path.isdir(
                        self.checkpoint_dir):
                    self._selection_notes.append(
                        f"checkpoint dir {self.checkpoint_dir} has no "
                        "weight files (.pt/.pth/.safetensors)")
                else:
                    self._selection_notes.append(
                        "no model checkpoint directory found"
                        + (f" at {self.checkpoint_dir}"
                           if self.checkpoint_dir else ""))
        if not self._candidates:
            reason = "; ".join(self._selection_notes) or "no model available"
            self._candidates = [_RulesBackend(
                f"rules fallback: {reason}")]

    @property
    def backend_name(self) -> str:
        return self._candidates[0].name if self._candidates else "rules"

    def status(self) -> dict:
        """Backend status for dashboard/health (does not force a load of a
        heavy model beyond import checks already done lazily)."""
        first = self._candidates[0]
        detail = getattr(first, "detail", "")
        load_error = getattr(first, "_load_error", None)
        return {
            "preference": self.preference,
            "backend": first.name,
            "backend_detail": detail,
            "checkpoint_dir": self.checkpoint_dir,
            "gguf_path": self.gguf_path,
            "notes": list(self._selection_notes),
            "load_error": load_error,
            "model_available": first.name != "rules" and not load_error,
        }

    def diagnose(self, text: str) -> dict:
        notes = list(self._selection_notes)
        for backend in self._candidates:
            if isinstance(backend, _RulesBackend):
                result = backend.diagnose(text)
                if self.preference != "rules":
                    result["source"] = "rules-fallback"
                return result
            try:
                result = backend.diagnose(text)
            except Exception as exc:  # model must never crash diagnosis
                result = None
                notes.append(f"{backend.name} error: {exc}")
            if result is not None:
                return result
            load_error = getattr(backend, "_load_error", None)
            notes.append(load_error or
                         f"{backend.name} produced no parseable FAULT line")
        result = _RulesBackend(
            "rules fallback: " + "; ".join(notes)).diagnose(text)
        result["source"] = "rules-fallback"
        return result


_ENGINE_CACHE: dict[tuple, InferenceEngine] = {}


def get_engine(checkpoint_dir: str | None = None,
               gguf_path: str | None = None,
               preference: str = "auto") -> InferenceEngine:
    """Cached engine (model bundles load once per process)."""
    key = (checkpoint_dir, gguf_path, (preference or "auto").lower())
    if key not in _ENGINE_CACHE:
        _ENGINE_CACHE[key] = InferenceEngine(checkpoint_dir, gguf_path,
                                            preference)
    return _ENGINE_CACHE[key]
