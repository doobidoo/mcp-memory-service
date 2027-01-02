"""`memory ask-install`: fetch the language model for the dashboard's Ask tab."""

import click

from .. import ask_model


@click.command("ask-install")
def ask_install() -> None:
    """Download the language model for the dashboard's Ask tab."""
    name, size = ask_model.MANIFEST["name"], ask_model.size_gb()
    click.echo(f"{name}, {size} GB, to {ask_model.MODEL_DIR}")
    try:
        ask_model.install(click.echo)
    except (OSError, ValueError) as exc:
        message = f"{exc}. Run the command again to continue."
        raise click.ClickException(message) from exc
    click.echo("Installed. Run `memory restart`, then open the dashboard's Ask tab.")
