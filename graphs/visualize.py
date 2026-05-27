"""
Generate and save a graph visualization of the support graph.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graphs.support_graph import build_support_graph


def save_graph_image(output_path: str = "docs/graph_visualization.png") -> str:
    """Compile the graph and save a Mermaid PNG (or text fallback)."""
    graph = build_support_graph()
    compiled = graph.compile()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Try to get the Mermaid diagram image from LangGraph
    try:
        png_bytes = compiled.get_graph().draw_mermaid_png()
        with open(output_path, "wb") as f:
            f.write(png_bytes)
        print(f"Graph PNG saved to {output_path}")
        return output_path
    except Exception as exc:
        print(f"PNG rendering unavailable ({exc}); saving Mermaid text instead.")

    # Fallback: save Mermaid source
    mermaid_path = output_path.replace(".png", ".mmd")
    try:
        mermaid_text = compiled.get_graph().draw_mermaid()
        with open(mermaid_path, "w") as f:
            f.write(mermaid_text)
        print(f"Mermaid diagram saved to {mermaid_path}")
        return mermaid_path
    except Exception as exc2:
        print(f"Mermaid export also failed: {exc2}")

    # Last resort: ASCII description
    ascii_path = output_path.replace(".png", ".txt")
    ascii_graph = """
Customer Support Squad – Graph Topology
========================================

         ┌──────────────┐
         │    START      │
         └──────┬───────┘
                │
         ┌──────▼───────┐
         │  Guardrails   │──── unsafe ────┐
         └──────┬───────┘                 │
                │ safe                    │
         ┌──────▼───────┐                 │
         │  Supervisor   │                 │
         └──────┬───────┘                 │
                │ intent_router            │
       ┌────────┼────────┬────────┐       │
       ▼        ▼        ▼        ▼       ▼
  ┌─────────┐┌──────────┐┌──────┐┌──────────────┐
  │ Billing ││Tech Supp.││Account││  Parallel    │
  │  Agent  ││  (RAG)   ││ Agent ││  Combos      │
  └────┬────┘└────┬─────┘└──┬───┘└──────┬───────┘
       └──────────┴─────────┴───────────┘
                          │
                   ┌──────▼───────┐
                   │   Reviewer    │
                   └──────┬───────┘
                          │ review_router
                ┌─────────┼──────────┐
                ▼         ▼          ▼
         ┌──────────┐  retry    ┌──────────┐
         │ Finalize │  ───►     │Escalation│
         │  (END)   │  Supervisor│  (END)   │
         └──────────┘           └──────────┘
"""
    with open(ascii_path, "w") as f:
        f.write(ascii_graph)
    print(f"ASCII graph saved to {ascii_path}")
    return ascii_path


if __name__ == "__main__":
    save_graph_image()
