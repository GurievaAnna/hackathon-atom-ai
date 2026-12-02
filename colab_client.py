"""Connect to the official Colab MCP server and accept tool calls as JSON lines."""

import argparse
import asyncio
import json
import site
import sys
from datetime import timedelta
from pathlib import Path

packages = Path(sys.prefix) / "colab-mcp-tools"
sys.path.insert(0, str(packages))
# Process pywin32's .pth file when the Windows packages are installed with --target.
site.addsitedir(str(packages))

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import McpError


async def list_tools(session):
    result = await session.list_tools()
    print(json.dumps([tool.model_dump() for tool in result.tools], ensure_ascii=True), flush=True)


def read_notebook(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return "\n\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")


async def run_notebook(session, code):
    added = await session.call_tool("add_code_cell", {"cellIndex": 0, "language": "python", "code": code})
    cell_id = (added.structuredContent or {}).get("newCellId")
    if not cell_id:
        raise SystemExit(added.model_dump_json())
    result = await session.call_tool("run_code_cell", {"cellId": cell_id})
    print(result.model_dump_json(), flush=True)
    outputs = (result.structuredContent or {}).get("outputs", [])
    return int(result.isError or any(output.get("output_type") == "error" for output in outputs))


async def main(connect, notebook_code):
    server = StdioServerParameters(
        command=sys.executable,
        args=[
            "-c",
            "import os, site; site.addsitedir(os.environ['PYTHONPATH']); from colab_mcp import main; main()",
        ],
        env={"PYTHONPATH": str(packages), "PYTHONUTF8": "1"},
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            if not connect:
                await list_tools(session)
                return 0

            print("Opening the official Colab connection in the browser.", flush=True)
            connection = await session.call_tool("open_colab_browser_connection", {})
            print(connection.model_dump_json(), flush=True)
            if not (connection.structuredContent or {}).get("result"):
                raise SystemExit("The Colab browser did not confirm the MCP connection.")
            if notebook_code is not None:
                return await run_notebook(session, notebook_code)
            await list_tools(session)

            while line := await asyncio.to_thread(sys.stdin.readline):
                try:
                    request = json.loads(line)
                except json.JSONDecodeError as error:
                    print(json.dumps({"isError": True, "error": str(error)}), flush=True)
                    continue
                if request.get("exit"):
                    return 0
                if request.get("list"):
                    await list_tools(session)
                    continue
                timeout_seconds = request.get("timeout_seconds")
                timeout = timedelta(seconds=timeout_seconds) if timeout_seconds is not None else None
                try:
                    result = await session.call_tool(request["tool"], request.get("arguments", {}), timeout)
                except McpError as error:
                    print(json.dumps({"isError": True, "error": error.error.model_dump()}), flush=True)
                    continue
                print(result.model_dump_json(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--connect", action="store_true")
    parser.add_argument("--notebook", type=Path, help="Run the Python cells of a local notebook in Colab.")
    args = parser.parse_args()
    code = read_notebook(args.notebook) if args.notebook else None
    raise SystemExit(asyncio.run(main(args.connect or args.notebook is not None, code)))
