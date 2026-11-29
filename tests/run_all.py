import importlib
import pkgutil
import sys
import traceback

import tests


def main() -> int:
    passed = 0
    failed = 0

    names = sorted(
        m.name for m in pkgutil.iter_modules(tests.__path__)
        if m.name.startswith("test_")
    )

    for name in names:
        module = importlib.import_module(f"tests.{name}")
        functions = sorted(
            attr for attr in dir(module)
            if attr.startswith("test_") and callable(getattr(module, attr))
        )

        for fn_name in functions:
            label = f"{name}.{fn_name}"
            try:
                getattr(module, fn_name)()
                passed += 1
                print(f"PASS  {label}")
            except Exception:
                failed += 1
                print(f"FAIL  {label}")
                traceback.print_exc()

    print()
    print(f"{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
