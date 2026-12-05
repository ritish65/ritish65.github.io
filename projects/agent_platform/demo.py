"""Demo: agent + MCP tools + memory + context engineering + streaming.

    python projects/agent_platform/demo.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_platform.mcp import McpClient
from agent_platform.agent import PlatformAgent


def main():
    server_cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "tools_server.py")]
    print("spawning MCP tools server subprocess...\n")

    with McpClient(server_cmd) as client:
        print(f"handshake complete — server: {client.server_info.get('name')} "
              f"v{client.server_info.get('version')}")
        agent = PlatformAgent(client)
        print(f"dynamic tool discovery found {len(agent.tool_catalog)} tools:")
        for name, spec in agent.tool_catalog.items():
            print(f"  - {name}: {spec['description'][:70]}")

        queries = [
            "I have hypertension and I take lisinopril — remember that.",
            "What are the interaction risks if I take warfarin and ibuprofen together?",
            "What is the ICD-10 billing code for hypertension?",
            "What is first-line treatment for high blood pressure?",
        ]

        for i, q in enumerate(queries, 1):
            print("\n" + "=" * 68)
            print(f"TURN {i}: {q}")
            print("-" * 68)
            result = agent.handle_query(q, stream=True)
            if result.tool_calls:
                print(f"tools invoked over MCP: {result.tool_calls}")
            # simulate streaming render
            print("answer (streamed): ", end="", flush=True)
            for ch in result.answer:
                print(ch, end="", flush=True)
                time.sleep(0.002)
            print()
            stats = result.context_stats
            print(f"context: {stats['total_tokens']} tokens "
                  f"(facts {stats['facts_tokens']}, recent {stats['recent_tokens']}, "
                  f"compacted {stats['compacted_tokens']})")

        print("\n" + "=" * 68)
        print("MEMORY STATE AFTER CONVERSATION")
        print("-" * 68)
        facts = agent.semantic.recall_about("user", min_confidence=0.0)
        for f in facts:
            print(f"  {f.subject}.{f.attribute} = {f.value} "
                  f"(confidence {f.effective_confidence():.2f}, accesses {f.access_count})")
        print(f"  episodic events logged: {len(agent.episodic)}")

        # context compaction proof: force many turns
        print("\nforcing 12 extra turns to trigger context compaction...")
        for j in range(12):
            agent.handle_query(f"quick followup number {j}", stream=False)
        assembled = agent.context.build("test", agent.episodic, [])
        s = assembled["stats"]
        print(f"  events total: {s['events_total']}, verbatim: {s['events_verbatim']}, "
              f"compacted: {s['events_compacted']}, compaction on: {s['compaction_applied']}")
        print(f"  context stays within budget: {s['total_tokens']} <= {agent.context.token_budget}")


if __name__ == "__main__":
    main()
