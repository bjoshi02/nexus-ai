"use client";

import { useRef, useState } from "react";

import {
  CloudUpload,
  FileText,
  X,
  LoaderCircle,
  Upload,
} from "lucide-react";

import { toast } from "sonner";

import type {
  UploadProgress,
} from "@/hooks/use-documents";

const MAX_FILE_SIZE = 10 * 1024 * 1024;

const ALLOWED_EXTENSIONS = [
  ".pdf",
  ".txt",
  ".docx",
];

interface DocumentUploadProps {
  uploading: boolean;
  disabled: boolean;
  progress: UploadProgress | null;
  onUpload: (files: File[]) => Promise<void>;
}

function formatSize(bytes: number) {
  if (bytes < 1024) {
    return `${bytes} B`;
  }

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }

  return `${(
    bytes /
    (1024 * 1024)
  ).toFixed(2)} MB`;
}

export function DocumentUpload({
  uploading,
  disabled,
  progress,
  onUpload,
}: DocumentUploadProps) {
  const [files, setFiles] = useState<File[]>([]);

  const [dragging, setDragging] =
    useState(false);

  const inputRef =
    useRef<HTMLInputElement>(null);

  function addFiles(incoming: File[]) {
    if (disabled) return;

    const validFiles: File[] = [];

    for (const file of incoming) {
      const extension =
        "." +
        file.name.split(".").pop()?.toLowerCase();

      if (
        !ALLOWED_EXTENSIONS.includes(extension)
      ) {
        toast.error(
          `${file.name}: unsupported file type`,
        );
        continue;
      }

      if (file.size > MAX_FILE_SIZE) {
        toast.error(
          `${file.name}: exceeds 10 MB limit`,
        );
        continue;
      }

      if (file.size === 0) {
        toast.error(`${file.name}: empty file`);
        continue;
      }

      validFiles.push(file);
    }

    setFiles((previous) => {
      const result = [...previous];

      for (const file of validFiles) {
        const exists = result.some(
          (item) =>
            item.name === file.name &&
            item.size === file.size &&
            item.lastModified ===
              file.lastModified,
        );

        if (!exists) result.push(file);
      }

      return result;
    });
  }

  async function handleUpload() {
    if (!files.length || disabled) return;

    const selectedFiles = [...files];

    setFiles([]);

    await onUpload(selectedFiles);
  }

  return (
    <section className="rounded-xl border border-border bg-surface p-4 sm:p-6">
      <div className="mb-5">
        <h2 className="text-base font-semibold">
          Upload documents
        </h2>

        <p className="mt-1 text-xs text-muted">
          Add documents to your searchable
          knowledge base.
        </p>
      </div>

      <input
        ref={inputRef}
        type="file"
        accept=".pdf,.txt,.docx"
        multiple
        hidden
        disabled={disabled}
        onChange={(event) => {
          addFiles(
            Array.from(event.target.files ?? []),
          );

          event.target.value = "";
        }}
      />

      <button
        type="button"
        disabled={disabled}
        onClick={() => inputRef.current?.click()}
        onDragOver={(event) => {
          event.preventDefault();

          if (!disabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);

          addFiles(
            Array.from(event.dataTransfer.files),
          );
        }}
        className={`flex w-full flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-10 transition ${
          dragging
            ? "border-accent bg-accent-soft"
            : "border-border bg-background hover:border-accent/60 hover:bg-accent-soft/30"
        }`}
      >
        <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-accent-soft text-accent-text">
          <CloudUpload size={28} />
        </div>

        <p className="text-sm font-medium">
          Drag and drop your documents
        </p>

        <p className="mt-2 text-xs text-muted">
          or{" "}
          <span className="font-medium text-accent-text">
            browse files
          </span>
        </p>

        <p className="mt-4 text-[11px] text-muted">
          PDF, TXT, DOCX · Maximum 10 MB per file
        </p>
      </button>

      {files.length > 0 && (
        <div className="mt-5 space-y-2">
          <p className="mb-3 text-xs font-medium text-muted">
            Selected files ({files.length})
          </p>

          {files.map((file, index) => (
            <div
              key={`${file.name}-${file.lastModified}-${index}`}
              className="flex items-center gap-3 rounded-lg border border-border p-3"
            >
              <FileText
                size={19}
                className="shrink-0 text-accent-text"
              />

              <div className="min-w-0 flex-1">
                <p className="truncate text-xs font-medium">
                  {file.name}
                </p>

                <p className="mt-1 text-[10px] text-muted">
                  {formatSize(file.size)}
                </p>
              </div>

              <button
                disabled={disabled}
                aria-label={`Remove ${file.name}`}
                onClick={() =>
                  setFiles((previous) =>
                    previous.filter(
                      (_, i) => i !== index,
                    ),
                  )
                }
                className="rounded-md p-2 text-muted hover:bg-surface-hover"
              >
                <X size={15} />
              </button>
            </div>
          ))}

          <div className="flex justify-end pt-3">
            <button
              disabled={disabled}
              onClick={() => void handleUpload()}
              className="flex items-center gap-2 rounded-lg bg-accent px-4 py-2.5 text-sm font-medium text-white hover:bg-accent-hover"
            >
              <Upload size={16} />
              Index {files.length}{" "}
              {files.length === 1
                ? "document"
                : "documents"}
            </button>
          </div>
        </div>
      )}

      {uploading && progress && (
        <div
          role="status"
          className="mt-5 rounded-xl border border-border bg-background p-4"
        >
          <div className="flex items-center gap-3">
            <LoaderCircle
              size={20}
              className="shrink-0 animate-spin text-accent"
            />

            <div className="min-w-0 flex-1">
              <p className="truncate text-xs font-medium">
                Indexing {progress.filename}
              </p>

              <p className="mt-1 text-[11px] text-muted">
                Processing file {progress.current}{" "}
                of {progress.total}
              </p>
            </div>
          </div>

          <div className="mt-4 h-1.5 overflow-hidden rounded-full bg-surface-hover">
            <div
              className="h-full rounded-full bg-accent transition-all"
              style={{
                width: `${
                  ((progress.current - 1) /
                    progress.total) *
                  100
                }%`,
              }}
            />
          </div>

          <p className="mt-3 text-[10px] text-muted">
            Extracting text, creating chunks and
            generating embeddings.
          </p>
        </div>
      )}
    </section>
  );
}