import sys
from tinygrad.llm.cli import main
if __name__ == "__main__":
  try: main()
  except KeyboardInterrupt:
    print("\n*** interrupted", file=sys.stderr, flush=True)
    sys.exit(130)
