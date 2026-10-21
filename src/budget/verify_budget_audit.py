"""Portable command wrapper; use the shared --config/--input/--output interface."""
from src.pipeline import main

if __name__ == "__main__":
    main(default_dataset='DB6', default_stage='check-indices', default_protocol='paired')
