from __future__ import annotations

from core.cli.commands import (
    handle_benchmark,
    handle_cluster,
    handle_eval,
    handle_ingest,
    handle_reflect,
    handle_screen,
    handle_telemetry,
)
from core.cli.inspect import handle_plugins, handle_sources, handle_status
from core.cli.parser import build_parser
from core.evaluate.plugins import PluginStore
from core.storage.repository import RadarRepository


def main() -> None:
    args = build_parser().parse_args()
    plugin_store = PluginStore()

    with RadarRepository() as repository:
        if args.cmd == "plugins":
            handle_plugins(plugin_store)
        elif args.cmd == "sources":
            handle_sources()
        elif args.cmd == "status":
            handle_status(repository)
        elif args.cmd == "ingest":
            handle_ingest(args, repository)
        elif args.cmd == "screen":
            handle_screen(args, repository)
        elif args.cmd == "cluster":
            handle_cluster(args, repository)
        elif args.cmd == "eval":
            handle_eval(args, repository, plugin_store)
        elif args.cmd == "reflect":
            handle_reflect(args, repository, plugin_store)
        elif args.cmd == "benchmark":
            handle_benchmark(args, repository, plugin_store)
        elif args.cmd == "telemetry":
            handle_telemetry(args, repository, plugin_store)


if __name__ == "__main__":
    main()
