import {
  Network,
  FileText,
  GitCompare,
  Search,
  Brain,
  ArrowUpRight,
} from "lucide-react";

import type { ChatMode } from "@/types/chat";

interface WelcomeScreenProps {
  mode: ChatMode;
  onPrompt: (prompt: string) => void;
}

const ragPrompts = [
  {
    icon: FileText,
    title: "Explore policies",
    prompt: "Summarize the employee leave policies.",
  },
  {
    icon: GitCompare,
    title: "Compare information",
    prompt: "Compare employee leave policies across years.",
  },
  {
    icon: Search,
    title: "Find precise answers",
    prompt: "What are the travel reimbursement limits?",
  },
  {
    icon: Brain,
    title: "Explore knowledge",
    prompt: "Summarize the available employee benefits.",
  },
];

const generalPrompts = [
  {
    icon: Brain,
    title: "Learn a concept",
    prompt: "Explain retrieval augmented generation.",
  },
  {
    icon: FileText,
    title: "Write something",
    prompt: "Draft a professional project summary.",
  },
  {
    icon: GitCompare,
    title: "Compare technologies",
    prompt: "Compare SQL and NoSQL databases.",
  },
  {
    icon: Search,
    title: "Solve a problem",
    prompt: "Explain how to design a scalable API.",
  },
];

export function WelcomeScreen({
  mode,
  onPrompt,
}: WelcomeScreenProps) {
  const prompts =
    mode === "rag" ? ragPrompts : generalPrompts;

  return (
    <div className="animate-enter mx-auto flex w-full max-w-2xl flex-col items-center px-2 py-10">
      <div className="mb-7 flex h-16 w-16 items-center justify-center rounded-2xl bg-accent text-white shadow-lg shadow-violet-500/15">
        <Network size={34} />
      </div>

      <p className="mb-3 text-[10px] font-semibold uppercase tracking-[0.25em] text-accent-text">
        Your intelligent AI workspace
      </p>

      <h2 className="text-center text-3xl font-semibold tracking-tight sm:text-4xl">
        Intelligence meets knowledge.
      </h2>

      <p className="mt-4 max-w-lg text-center text-sm leading-relaxed text-muted">
        {mode === "rag"
          ? "Ask questions, explore your documents and discover grounded insights with NexusAI."
          : "Explore ideas, solve problems and interact directly with your language model."}
      </p>

      <div className="mt-10 grid w-full gap-3 sm:grid-cols-2">
        {prompts.map(({ icon: Icon, title, prompt }) => (
          <button
            key={title}
            onClick={() => onPrompt(prompt)}
            className="group rounded-xl border border-border bg-surface p-4 text-left transition hover:border-accent/50 hover:bg-surface-hover"
          >
            <div className="mb-4 flex items-center justify-between">
              <Icon
                size={20}
                className="text-accent-text"
              />

              <ArrowUpRight
                size={15}
                className="text-muted opacity-0 transition group-hover:opacity-100"
              />
            </div>

            <p className="text-sm font-medium">
              {title}
            </p>

            <p className="mt-1.5 text-xs leading-relaxed text-muted">
              {prompt}
            </p>
          </button>
        ))}
      </div>
    </div>
  );
}