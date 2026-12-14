"""arXiv Radar: Autonomous Semantic Literature Monitoring & Synthesis Engine.

Fetches recent arXiv preprints, embeds titles/abstracts via ONNX FastEmbed,
ranks them by cosine similarity against configurable research profiles, and
delivers weekly and monthly English research digests (PDF + Markdown) to Telegram.
"""

__version__ = "0.1.0"
