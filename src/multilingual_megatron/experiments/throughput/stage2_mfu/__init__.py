"""Modular implementation helpers for the Stage 2 MFU controller.

Profiles and pure metrics/forecasts remain separate from allocation inventory,
runtime command construction, launch lifecycle control, evidence validation,
campaign policy, and reader-facing reporting. The historical
``otus_stage2_mfu`` module is the stable import and CLI facade.
"""
