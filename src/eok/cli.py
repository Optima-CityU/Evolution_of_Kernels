from pathlib import Path

from cyclopts import App
from rich import print

from .constants import app_dirs

eok_app = App()

@eok_app.default
def print_help_str():
    help_str = (
        "[green]Evolution of Kernels Cli Tools[green]\n"
        "[bold red]This is a TestVersion, DO NOT use in production.[/bold red]"
    )
    print(help_str)
    exit(0)

def cli_main():
    eok_app()

if __name__ == "__main__":
    eok_app()