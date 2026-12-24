"""The heart of Manga Studio: models, interfaces (ports) and the pipeline.

Rule: nothing in here imports an AI, web, HTTP, imaging or queue library.
tests/test_architecture.py fails the build if that rule is broken.
"""
