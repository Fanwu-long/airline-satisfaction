"""Default to the independent research CLI; legacy CLI remains explicit."""

from .research.cli import main

if __name__ == "__main__":
    main()
