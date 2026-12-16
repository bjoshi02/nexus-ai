"use client";

import Link from "next/link";

import { usePathname } from "next/navigation";

import {
  Plus,
  MessageSquare,
  Database,
  ChartNoAxesCombined,
  Settings,
  Trash2,
  Moon,
  Sun,
  X,
  Network,
} from "lucide-react";

import { useTheme } from "next-themes";

import { BackendStatus } from "./backend-status";

import type { Conversation } from "@/types/chat";

interface SidebarProps {
  conversations?: Conversation[];
  activeId?: string | null;
  loading?: boolean;
  onNew?: () => void;
  onSelect?: (id: string) => void;
  onDelete?: (id: string) => void;
  onClose?: () => void;
}

export function Sidebar({
  conversations = [],
  activeId = null,
  loading = false,
  onNew,
  onSelect,
  onDelete,
  onClose,
}: SidebarProps) {
  const pathname = usePathname();

  const { resolvedTheme, setTheme } =
    useTheme();

  const navigation = [
    {
      label: "AI Chat",
      href: "/",
      icon: MessageSquare,
      enabled: true,
    },
    {
      label: "Knowledge Base",
      href: "/documents",
      icon: Database,
      enabled: true,
    },
    {
      label: "Evaluation",
      href: "/evaluation",
      icon: ChartNoAxesCombined,
      enabled: false,
    },
    {
      label: "Settings",
      href: "/settings",
      icon: Settings,
      enabled: false,
    },
  ];

  const newButtonClass =
    "flex w-full items-center justify-center " +
    "gap-2 rounded-xl bg-accent px-4 py-3 " +
    "text-sm font-semibold text-white " +
    "transition hover:bg-accent-hover";

  return (
    <aside className="flex h-full w-[264px] shrink-0 flex-col border-r border-border bg-sidebar p-4">
      <div className="mb-8 flex items-center gap-3 px-2">
        <Link
          href="/"
          className="flex h-10 w-10 items-center justify-center rounded-xl bg-accent text-white"
        >
          <Network size={23} />
        </Link>

        <div className="flex-1">
          <h1 className="text-lg font-bold tracking-tight">
            NexusAI
          </h1>

          <p className="text-[10px] uppercase tracking-[0.16em] text-muted">
            Intelligence workspace
          </p>
        </div>

        <button
          onClick={onClose}
          aria-label="Close sidebar"
          className="text-muted md:hidden"
        >
          <X size={20} />
        </button>
      </div>

      {onNew ? (
        <button
          disabled={loading}
          onClick={() => {
            onNew();
            onClose?.();
          }}
          className={newButtonClass}
        >
          <Plus size={18} />
          New conversation
        </button>
      ) : (
        <Link
          href="/?new=1"
          onClick={onClose}
          className={newButtonClass}
        >
          <Plus size={18} />
          New conversation
        </Link>
      )}

      <p className="mb-2 mt-8 px-3 text-[10px] font-semibold uppercase tracking-widest text-muted">
        Workspace
      </p>

      <nav className="space-y-1">
        {navigation.map(
          ({
            label,
            href,
            icon: Icon,
            enabled,
          }) => {
            const active = pathname === href;

            const className =
              "flex w-full items-center gap-3 " +
              "rounded-lg px-3 py-2.5 text-sm " +
              (active
                ? "bg-accent-soft font-medium text-accent-text"
                : "text-muted hover:bg-surface-hover");

            return enabled ? (
              <Link
                key={href}
                href={href}
                onClick={onClose}
                aria-current={
                  active ? "page" : undefined
                }
                className={className}
              >
                <Icon size={18} />
                {label}
              </Link>
            ) : (
              <button
                key={href}
                disabled
                className={className}
              >
                <Icon size={18} />
                <span className="flex-1 text-left">
                  {label}
                </span>
                <span className="text-[9px]">
                  SOON
                </span>
              </button>
            );
          },
        )}
      </nav>

      {pathname === "/" && (
        <>
          <p className="mb-3 mt-8 px-3 text-[10px] font-semibold uppercase tracking-widest text-muted">
            Recent conversations
          </p>

          <div className="min-h-0 flex-1 space-y-1 overflow-y-auto">
            {conversations.map((conversation) => (
              <div
                key={conversation.id}
                className={`group flex items-center rounded-lg ${
                  conversation.id === activeId
                    ? "bg-surface-hover"
                    : "hover:bg-surface-hover"
                }`}
              >
                <button
                  disabled={loading}
                  onClick={() => {
                    onSelect?.(conversation.id);
                    onClose?.();
                  }}
                  className="flex min-w-0 flex-1 items-center gap-2 px-3 py-3 text-left text-xs"
                >
                  <MessageSquare
                    size={14}
                    className="shrink-0 text-muted"
                  />

                  <span className="truncate">
                    {conversation.title}
                  </span>
                </button>

                <button
                  disabled={loading}
                  onClick={() =>
                    onDelete?.(conversation.id)
                  }
                  aria-label={`Delete ${conversation.title}`}
                  className="mr-2 rounded-md p-1.5 text-muted hover:bg-red-500/10 hover:text-red-500"
                >
                  <Trash2 size={13} />
                </button>
              </div>
            ))}
          </div>
        </>
      )}

      {pathname !== "/" && (
        <div className="flex-1" />
      )}

      <div className="mt-4 space-y-4 border-t border-border px-2 pt-4">
        <BackendStatus />

        <button
          onClick={() =>
            setTheme(
              resolvedTheme === "dark"
                ? "light"
                : "dark",
            )
          }
          className="flex w-full items-center gap-3 rounded-lg p-2 text-sm text-muted hover:bg-surface-hover"
        >
          <Sun
            size={17}
            className="hidden dark:block"
          />

          <Moon
            size={17}
            className="dark:hidden"
          />

          <span className="hidden dark:inline">
            Light mode
          </span>

          <span className="dark:hidden">
            Dark mode
          </span>
        </button>

        <p className="px-2 text-[10px] text-muted">
          NEXUSAI · V0.1.0
        </p>
      </div>
    </aside>
  );
}