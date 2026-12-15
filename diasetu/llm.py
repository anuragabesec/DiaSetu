"""LLM client: any OpenAI-compatible endpoint (vLLM, Ollama, Groq, Together, ...) with a
persistent SQLite cache, call counting and a deterministic mock for offline testing."""
import hashlib, json, re, sqlite3, threading, time, random
from pathlib import Path


class LLM:
    def __init__(self, cfg: dict, cache_path: str, mock: bool = False):
        self.cfg = cfg
        self.mock = mock
        self.model = cfg.get("model", "mock")
        self.max_tokens = cfg.get("max_tokens", 450)
        self.temperature = cfg.get("temperature", 0.2)
        self.use_cache = True
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(cache_path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
        self._lock = threading.Lock()
        if not mock:
            from openai import OpenAI
            self.client = OpenAI(base_url=cfg["base_url"], api_key=cfg.get("api_key", "EMPTY"),
                                 timeout=cfg.get("timeout", 180), max_retries=0)

    def _key(self, messages, max_tokens, temperature):
        raw = json.dumps([self.model, messages, max_tokens, temperature], ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def chat(self, system: str, user: str, max_tokens: int = None, temperature: float = None, ctr: dict = None) -> str:
        if max_tokens is None and re.search(r"\[\[TASK:(decompose|keyfacts)\]\]", system):
            max_tokens = max(700, self.max_tokens)   # long claim lists must not be cut off
        max_tokens = max_tokens or self.max_tokens
        temperature = self.temperature if temperature is None else temperature
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if ctr is not None:
            ctr["llm_calls"] = ctr.get("llm_calls", 0) + 1
        k = self._key(messages, max_tokens, temperature)
        if self.use_cache:
            with self._lock:
                row = self._db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
            if row:
                return row[0]
        out = self._mock(system, user) if self.mock else self._call(messages, max_tokens, temperature)
        if self.use_cache:
            with self._lock:
                self._db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, out))
                self._db.commit()
        return out

    def _call(self, messages, max_tokens, temperature):
        delay = 2.0
        for attempt in range(8):
            try:
                r = self.client.chat.completions.create(model=self.model, messages=messages,
                                                        max_tokens=max_tokens, temperature=temperature)
                return (r.choices[0].message.content or "").strip()
            except Exception as e:  # rate limits, timeouts, server restarts
                if attempt == 7 or ("500" in str(e) and attempt >= 2):   # server-side aborts: give up after 3 tries
                    raise
                if "Connection" in type(e).__name__ or "Connection" in str(e):
                    self._restart_ollama()
                time.sleep(delay + random.random())
                delay = min(delay * 2, 60)

    _restart_lock = threading.Lock()
    _last_restart = 0.0

    def _restart_ollama(self):
        """If a local Ollama server died, start it again (at most once a minute)."""
        import shutil, subprocess, os
        if "11434" not in self.cfg.get("base_url", "") or not shutil.which("ollama"):
            return
        with LLM._restart_lock:
            if time.time() - LLM._last_restart < 60:
                return
            LLM._last_restart = time.time()
            env = dict(os.environ, OLLAMA_NUM_PARALLEL=os.environ.get("OLLAMA_NUM_PARALLEL", "8"),
                       OLLAMA_CONTEXT_LENGTH="8192", CUDA_VISIBLE_DEVICES=os.environ.get("OLLAMA_GPU", "0"))
            subprocess.Popen(["ollama", "serve"], env=env, stdout=open("ollama_restart.log", "a"),
                             stderr=subprocess.STDOUT, start_new_session=True)
            time.sleep(20)

    # ------------------------------------------------------------------ mock
    def _mock(self, system: str, user: str) -> str:
        m = re.search(r"\[\[TASK:(\w+)\]\]", system)
        task = m.group(1) if m else "answer"
        sents = lambda t: [s.strip() for s in re.split(r"(?<=[.!?।])\s+", t) if len(s.strip()) > 20]
        if task == "intent":
            return json.dumps({"intent": "define", "simple_requested": "simple" in user.lower()})
        if task in ("decompose", "keyfacts"):
            body = user.split("TEXT:", 1)[-1]
            cl = []
            for s in sents(body)[:6]:
                cites = re.findall(r"\[([EK]\d+)\]", s)
                cl.append({"claim": re.sub(r"\s*\[[EK]\d+\]", "", s), "cites": cites})
            return json.dumps(cl)
        if task == "react":
            if "Observation:" in user:
                return "Final Answer: " + self._mock_answer(user)
            return "Thought: I should search.\nAction: search_evidence[diabetes]"
        if task in ("repair", "render", "simplify"):
            body = user.split("TEXT:", 1)[-1] if "TEXT:" in user else user
            return body.strip()[:1200]
        return self._mock_answer(user)

    def _mock_answer(self, user: str) -> str:
        ev = re.findall(r"\[(E\d+|K\d+)\]\s*([^\n]+)", user)
        parts = []
        for pid, txt in ev[:3]:
            first = re.split(r"(?<=[.!?])\s+", txt)[0][:220]
            parts.append(f"{first} [{pid}]")
        if not parts:
            parts = ["Diabetes is a long-term condition in which blood sugar stays high. An HbA1c of 6.5% or higher indicates diabetes."]
        ans = " ".join(parts)
        if "Final answer:" in user:
            letters = re.findall(r"^([A-D])\.", user, re.M)
            choice = "yes" if "yes / no / maybe" in user else (letters[0] if letters else "A")
            ans += f"\nFinal answer: {choice}"
        return ans
