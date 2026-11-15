"""
Taste profile: weighted liked/disliked tags, computed from the reading list.

How a tag weight is computed:
    weight(tag) = sum(rating - mean_rating for series with tag) / (count + SMOOTHING)

- Subtracting the mean means "rated higher/lower than you usually rate",
  so a harsh or generous rater gets the same profile shape.
- SMOOTHING shrinks tags seen only a few times toward 0.
- MIN_SERIES: a tag on fewer than 3 rated series gets no weight at all.
  Smoothing alone was not enough: on my list one 10/10 series gave Sci-Fi
  and Military +0.30 each, above Action (+0.19, on 19 series), and the agent
  then searched for those rare tags.

Manual adjustments (from free-text feedback, see feedback.py) are stored
separately and added on top, so recomputing from ratings never erases them.

Files:
  reading_list.json  - source of truth: rated series with MangaDex ids
  profile.json       - saved adjustments + last computed weights (for inspection)
"""

import json
from collections import defaultdict
from pathlib import Path

READING_LIST_PATH = Path("reading_list.json")
PROFILE_PATH = Path("profile.json")
SMOOTHING = 2
MIN_SERIES = 3  # a tag needs this many rated series before it counts as evidence
# Weights closer to 0 than this are not shown as liked or disliked. With my
# ratings (standard deviation 1.26) chance alone moves a weight by about 0.3,
# and the agent treats "disliked" as a hard exclude: at the old cutoff of 0.1
# it excluded Reincarnation (-0.24) and Magic (-0.14), tags on 12 and 14 of the
# series I read, including several favorites.
MIN_WEIGHT = 0.25
TOP_N = 8  # how many liked / disliked tags to show the model

# MangaDex's "content" tag group: content warnings, not genres. Liking Berserk
# does not mean "wants sexual violence", so these may only appear as DISLIKES.
CONTENT_WARNING_TAGS = {"Gore", "Sexual Violence"}


def load_reading_list(path=READING_LIST_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_reading_list(entries, path=READING_LIST_PATH):
    Path(path).write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")


def format_reading_list(entries):
    """'- Title (rating)' lines, highest rated first. Used in both agent and baseline prompts."""
    ordered = sorted(entries, key=lambda e: -(e.get("rating") or 0))
    return "\n".join(f"- {e['title']} ({e.get('rating', '?')})" for e in ordered)


def compute_tag_weights(entries, adjustments=None):
    """{tag: weight} from rated entries, plus any manual adjustments."""
    rated = [e for e in entries if e.get("rating") is not None]
    if not rated:
        return dict(adjustments or {})
    mean = sum(e["rating"] for e in rated) / len(rated)

    totals, counts = defaultdict(float), defaultdict(int)
    for entry in rated:
        for tag in entry["tags"]:
            totals[tag] += entry["rating"] - mean
            counts[tag] += 1
    weights = {tag: totals[tag] / (counts[tag] + SMOOTHING)
               for tag in totals if counts[tag] >= MIN_SERIES}

    for tag, delta in (adjustments or {}).items():
        weights[tag] = weights.get(tag, 0.0) + delta
    return weights


def liked_and_disliked(weights, top_n=TOP_N):
    """Two lists of (tag, weight), strongest first: liked tags and disliked tags."""
    ordered = sorted(weights.items(), key=lambda item: item[1], reverse=True)
    liked = [(t, w) for t, w in ordered if w >= MIN_WEIGHT and t not in CONTENT_WARNING_TAGS][:top_n]
    disliked = [(t, w) for t, w in reversed(ordered) if w <= -MIN_WEIGHT][:top_n]
    return liked, disliked


def summarize_profile(weights, top_n=TOP_N):
    """Short text for the prompt, e.g. 'Liked tags: Action (+1.2), ...'."""
    liked, disliked = liked_and_disliked(weights, top_n)
    fmt = lambda pairs: ", ".join(f"{t} ({w:+.1f})" for t, w in pairs) or "none yet"
    return f"Liked tags: {fmt(liked)}\nDisliked tags: {fmt(disliked)}"


def load_adjustments(path=PROFILE_PATH):
    if Path(path).exists():
        return json.loads(Path(path).read_text(encoding="utf-8")).get("adjustments", {})
    return {}


def save_profile(entries, adjustments, path=PROFILE_PATH):
    """Recompute weights and save them with the adjustments that produced them."""
    weights = compute_tag_weights(entries, adjustments)
    data = {"adjustments": adjustments,
            "weights": dict(sorted(weights.items(), key=lambda kv: -kv[1]))}
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return weights
