from pathlib import Path
from uuid import uuid4

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent


class ShowingProgress(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        if msg["msg_type"] == "stream":
            print(msg["content"]["text"], end="", flush=True)
        return super().process_message(msg, cell, cell_index)


def main():
    notebook = nbformat.read(HERE / "Обучение.ipynb", as_version=4)
    runner = ShowingProgress(
        notebook, timeout=None, kernel_name="python3",
        resources={"metadata": {"path": str(HERE)}},
    )
    output = HERE / "Обучение with results.ipynb"
    if output.exists():
        output = HERE / f"Обучение {uuid4().hex[:8]} with results.ipynb"

    try:
        runner.execute()
    finally:
        nbformat.write(notebook, output)
        print(f"Ноутбук сохранён: {output}", flush=True)


if __name__ == "__main__":
    main()
