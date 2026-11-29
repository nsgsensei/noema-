import importlib
import sys


def main():
    if len(sys.argv) < 2:
        print("usage: python -m tests.run_selected test_module [...]")
        return

    passed = 0
    failed = 0

    for name in sys.argv[1:]:
        module = importlib.import_module(f"tests.{name}")
        for attr in sorted(dir(module)):
            if not attr.startswith("test_"):
                continue
            try:
                getattr(module, attr)()
            except Exception as exc:
                failed += 1
                print(f"FAIL  {name}.{attr}")
                print(f"      {type(exc).__name__}: {exc}")
            else:
                passed += 1
                print(f"PASS  {name}.{attr}")

    print(f"\n{passed} passed, {failed} failed")


if __name__ == "__main__":
    main()
