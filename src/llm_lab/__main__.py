"""Makes `python -m llm_lab` work.

The console script `llm-lab` is defined in pyproject.toml and is what you use
day to day. Debuggers cannot launch a console script directly, so this gives
them a module to run instead. Both end up calling the same main().
"""

from .cli import main

if __name__ == "__main__":
    main()
