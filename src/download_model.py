"""Resumable multi-threaded HTTP Range downloader for large HuggingFace safetensors files."""

from __future__ import annotations

import concurrent.futures
import json
import threading
import time
from pathlib import Path

import requests


def resolve_url(repo_url: str) -> tuple[str, int]:
    r = requests.get(repo_url, allow_redirects=True, stream=True, timeout=30)
    r.raise_for_status()
    url = r.url
    total = int(r.headers["content-length"])
    r.close()
    return url, total


def download_resumable(
    repo_id: str,
    filename: str,
    dest_dir: Path,
    chunk_size: int = 4 * 1024 * 1024,
    workers: int = 16,
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    final_path = dest_dir / filename
    part_path = dest_dir / f"{filename}.part"
    state_path = dest_dir / f"{filename}.chunks.json"
    repo_url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"

    url, total_size = resolve_url(repo_url)
    if final_path.is_file() and final_path.stat().st_size == total_size:
        print(f"Already downloaded: {final_path} ({total_size / 1e9:.3f} GB)", flush=True)
        return final_path

    n_chunks = (total_size + chunk_size - 1) // chunk_size
    done_chunks: set[int] = set()
    if part_path.is_file() and state_path.is_file():
        saved = json.loads(state_path.read_text(encoding="utf-8"))
        if saved.get("total_size") == total_size and saved.get("chunk_size") == chunk_size:
            done_chunks = set(saved.get("done", []))
    else:
        with part_path.open("wb") as f:
            f.truncate(total_size)

    pending = [i for i in range(n_chunks) if i not in done_chunks]
    done_bytes = sum(min(chunk_size, total_size - i * chunk_size) for i in done_chunks)
    print(
        f"Downloading {repo_id}/{filename}: {total_size / 1e9:.3f} GB "
        f"({len(done_chunks)}/{n_chunks} chunks already done, {len(pending)} left)",
        flush=True,
    )

    lock = threading.Lock()
    url_ref = [url]
    t0 = time.time()
    session_bytes = [0]
    last_log = [t0]

    def fetch_chunk(cid: int) -> None:
        start = cid * chunk_size
        end = min(total_size - 1, start + chunk_size - 1)
        expected_len = end - start + 1
        for attempt in range(8):
            try:
                cur_url = url_ref[0]
                resp = requests.get(
                    cur_url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=30,
                )
                if resp.status_code in (401, 403):
                    with lock:
                        url_ref[0], _ = resolve_url(repo_url)
                    continue
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status_code}")
                data = resp.content
                if len(data) != expected_len:
                    raise RuntimeError(f"Short read {len(data)} != {expected_len}")
                with lock:
                    with part_path.open("r+b") as f:
                        f.seek(start)
                        f.write(data)
                    done_chunks.add(cid)
                    session_bytes[0] += expected_len
                    if len(done_chunks) % 10 == 0 or len(done_chunks) == n_chunks:
                        state_path.write_text(
                            json.dumps({"total_size": total_size, "chunk_size": chunk_size, "done": sorted(done_chunks)}),
                            encoding="utf-8",
                        )
                    now = time.time()
                    if now - last_log[0] >= 15.0 or len(done_chunks) == n_chunks:
                        tot_done = done_bytes + session_bytes[0]
                        speed = session_bytes[0] / max(now - t0, 0.1) / 1e6
                        pct = 100.0 * tot_done / total_size
                        eta_min = ((total_size - tot_done) / 1e6 / max(speed, 0.05)) / 60.0
                        print(
                            f"  {pct:5.1f}% ({tot_done/1e9:.2f}/{total_size/1e9:.2f} GB) | "
                            f"{speed:.2f} MB/s | ETA ~{eta_min:.1f} min",
                            flush=True,
                        )
                        last_log[0] = now
                return
            except Exception as exc:
                time.sleep(min(10.0, 1.5 ** attempt))
                if attempt == 7:
                    raise RuntimeError(f"Chunk {cid} failed after retries: {exc}") from exc

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(fetch_chunk, pending))

    assert len(done_chunks) == n_chunks
    if final_path.exists():
        final_path.unlink()
    part_path.rename(final_path)
    if state_path.exists():
        state_path.unlink()
    print(f"Completed {final_path} in {(time.time() - t0)/60:.1f} min", flush=True)
    return final_path


if __name__ == "__main__":
    download_resumable(
        "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
        "model.safetensors",
        Path(__file__).resolve().parents[1] / "models" / "base_qwen25_7b_4bit",
    )
