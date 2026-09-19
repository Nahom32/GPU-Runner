import typer

app = typer.Typer()


@app.callback(invoke_without_command=True)
def default(ctx: typer.Context) -> None:
    """High-level CLI to ``gpu-run``'s supervisor."""
    if ctx.invoked_subcommand is None:
        typer.echo("Run 'gpu-run --help' for available commands.")
        raise typer.Exit()