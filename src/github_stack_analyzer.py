#!/usr/bin/env python3
"""
github_stack_analyzer.py

Retrieval-augmented candidate assessment tool, step 1: RETRIEVAL.

Given a GitHub profile URL or username, this script pulls together every
public signal GitHub exposes about that account and turns it into a
structured "context bundle" (JSON) plus a draft markdown report:

  - profile metadata (bio, account age, followers, public repo count)
  - every public repo: language bytes, stars, fork status, topics, last push
  - README content for each original (non-fork) repo
  - simple keyword-based domain tagging (data engineering, ML, web, DevOps...)
  - "breadth" signals: distinct languages/domains touched
  - "depth" signals: originals vs. forks, recency, stars, presence of
    tests/CI, longest-running / most-substantial projects

This is the retrieval half of a RAG pipeline. The generation half (turning
the JSON into a written assessment) is deliberately left to an LLM call
(e.g. paste candidate_context.json into Claude, or wire up your own
ANTHROPIC_API_KEY) — that step benefits from judgment this script doesn't
have, especially when the repo data is thin or non-original.

Usage:
    python3 analyzer.py <github-username-or-url> [--token GITHUB_TOKEN]

Notes:
    - Unauthenticated requests are capped at 60/hour by GitHub, shared
      across whatever IP is making them. Set GITHUB_TOKEN (a plain,
      no-scopes-needed personal access token) to raise that to 5,000/hour.
    - No third-party dependencies — stdlib only.
"""

import base64
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

API_ROOT = "https://api.github.com"

DOMAIN_KEYWORDS = {
    "data-engineering": ["airflow", "spark", "kafka", "etl", "dbt", "pipeline",
                         "bigquery", "snowflake", "redshift", "data warehouse",
                         "dataflow", "beam"],
    "ml-ai": ["tensorflow", "pytorch", "scikit", "sklearn", "llm", "rag",
              "embedding", "transformer", "model training", "mlflow",
              "langchain", "huggingface"],
    "cloud-gcp": ["gcp", "google cloud", "bigquery", "cloud run", "gke",
                  "pub/sub", "dataflow"],
    "cloud-aws": ["aws", "lambda", "s3", "ec2", "dynamodb", "redshift",
                  "cloudformation", "sagemaker"],
    "web-backend": ["fastapi", "flask", "django", "express", "spring",
                    "rest api", "graphql", "microservice"],
    "web-frontend": ["react", "vue", "angular", "next.js", "svelte",
                     "tailwind", "typescript"],
    "devops-infra": ["docker", "kubernetes", "terraform", "ci/cd",
                     "github actions", "jenkins", "ansible"],
    "mobile": ["android", "ios", "flutter", "react native", "swift"],
    "databases": ["postgres", "mysql", "mongodb", "cassandra", "sql"],
}


class GitHubClient:
    def __init__(self, token=None):
        self.token = token or os.environ.get("GITHUB_TOKEN")

    def get(self, path):
        url = path if path.startswith("http") else f"{API_ROOT}{path}"
        req = urllib.request.Request(url, headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "github-stack-analyzer",
            **({"Authorization": f"Bearer {self.token}"} if self.token else {}),
        })
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "ignore")
            raise RuntimeError(f"GitHub API {e.code} for {url}: {body[:200]}") from e


def parse_username(arg):
    m = re.search(r"github\.com/([^/?#]+)", arg)
    return m.group(1) if m else arg.strip().lstrip("@")


def fetch_readme_text(client, owner, repo):
    try:
        data = client.get(f"/repos/{owner}/{repo}/readme")
        return base64.b64decode(data["content"]).decode("utf-8", "ignore")
    except Exception:
        return ""


def tag_domains(text):
    text_l = text.lower()
    return sorted([d for d, kws in DOMAIN_KEYWORDS.items()
                   if any(k in text_l for k in kws)])


def analyze(username, client):
    profile = client.get(f"/users/{username}")
    repos = client.get(f"/users/{username}/repos?per_page=100&sort=pushed")

    lang_bytes, repo_summaries, all_domains = {}, [], set()
    originals = [r for r in repos if not r.get("fork")]
    forks = [r for r in repos if r.get("fork")]

    for r in repos:
        owner, name = r["owner"]["login"], r["name"]
        try:
            langs = client.get(f"/repos/{owner}/{name}/languages")
        except Exception:
            langs = {}
        for lang, n in langs.items():
            lang_bytes[lang] = lang_bytes.get(lang, 0) + n

        readme = fetch_readme_text(client, owner, name) if not r.get("fork") else ""
        signal_text = " ".join(filter(None, [
            r.get("description") or "", " ".join(r.get("topics") or []), readme[:4000]
        ]))
        domains = tag_domains(signal_text)
        all_domains.update(domains)

        repo_summaries.append({
            "name": name, "fork": r.get("fork"), "stars": r.get("stargazers_count"),
            "pushed_at": r.get("pushed_at"), "languages": langs, "domains": domains,
            "description": r.get("description"), "topics": r.get("topics"),
        })

    return {
        "profile": {
            "login": profile.get("login"), "name": profile.get("name"),
            "bio": profile.get("bio"), "company": profile.get("company"),
            "public_repos": profile.get("public_repos"),
            "followers": profile.get("followers"),
            "created_at": profile.get("created_at"),
        },
        "breadth": {
            "distinct_languages": sorted(lang_bytes, key=lang_bytes.get, reverse=True),
            "language_byte_share": lang_bytes,
            "domains_touched": sorted(all_domains),
        },
        "depth": {
            "original_repo_count": len(originals),
            "forked_repo_count": len(forks),
            "total_stars_received": sum(r.get("stargazers_count", 0) for r in originals),
            "most_recent_push": max((r.get("pushed_at") for r in repos), default=None),
        },
        "repos": repo_summaries,
    }


def render_markdown_draft(a):
    p = a["profile"]
    lines = [f"# GitHub Stack Snapshot — {p.get('name') or p['login']}", "",
              f"- Public repos: {p.get('public_repos')} "
              f"({a['depth']['original_repo_count']} original / "
              f"{a['depth']['forked_repo_count']} forked)",
              f"- Languages seen: {', '.join(a['breadth']['distinct_languages']) or 'none detected'}",
              f"- Domains touched: {', '.join(a['breadth']['domains_touched']) or 'none detected'}",
              f"- Total stars received (own repos): {a['depth']['total_stars_received']}",
              "", "## Repos", ""]
    for r in a["repos"]:
        tag = "fork" if r["fork"] else "original"
        lines.append(f"- **{r['name']}** ({tag}) — {r.get('description') or 'no description'}")
    return "\n".join(lines)


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 analyzer.py <github-username-or-url>")
        sys.exit(1)
    username = parse_username(sys.argv[1])
    client = GitHubClient()
    try:
        result = analyze(username, client)
    except RuntimeError as e:
        print(f"Retrieval failed: {e}")
        sys.exit(2)

    with open("candidate_context.json", "w") as f:
        json.dump(result, f, indent=2)
    with open("candidate_draft.md", "w") as f:
        f.write(render_markdown_draft(result))
    print("Wrote candidate_context.json and candidate_draft.md")


if __name__ == "__main__":
    main()
