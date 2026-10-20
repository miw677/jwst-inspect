import { useState } from "react";
import { copyText } from "../storage";

const GWEN = "https://gitlab.com/gwen-sarapata/jwst_inspect-autonomous";
const FORK = "https://gitlab.com/nvidia-harvard/jwst_inspect-autonomous";

/** A path shown short; click it and it unpacks into clickable pieces with copy buttons. */
export function PathChip({ kind, full, url, branch, missing = false, fullLabel = false }: { kind: "repo" | "box" | "branch" | "fork"; full: string; url: string; branch?: string; missing?: boolean; fullLabel?: boolean }) {
  const [open, setOpen] = useState(false);
  const [copied, setCopied] = useState<string | null>(null);
  const segs = full.replace(/\/+$/, "").split("/").filter(Boolean);
  const isDir = /\/$/.test(full);
  const keep = fullLabel ? 99 : 2;
  const label = (segs.length > keep ? "…/" : full.startsWith("/") ? "/" : "") + segs.slice(-keep).join("/") + (isDir ? "/" : "");
  const flash = (what: string, text: string) => copyText(text).then(() => { setCopied(what); window.setTimeout(() => setCopied(null), 1500); });
  const where = missing ? "Not found on the main branch (the words need a fix)" : kind === "repo" ? "Team repository, main branch" : kind === "fork" ? `Branch ${branch} on the NVIDIA fork, not merged` : kind === "box" ? "On the workstation (jwst-ws)" : url.includes("nvidia-harvard") ? "Branch on the NVIDIA fork" : "Branch on the team repository";
  const treeBase = kind === "fork" ? `${FORK}/-/tree/${branch}` : `${GWEN}/-/tree/main`;
  const blobBase = kind === "fork" ? `${FORK}/-/blob/${branch}` : `${GWEN}/-/blob/main`;
  let acc = "";
  return (
    <span className={`pth${missing ? " missing" : ""}`} data-kind={kind}>
      <button type="button" className="pbtn" aria-expanded={open} title={full} onClick={(e) => { e.stopPropagation(); setOpen(!open); }}>
        <code>{label}</code>
      </button>
      {open && (
        <span className="unpack" onClick={(e) => e.stopPropagation()}>
          <span className="where">{where}</span>
          <span className="crumbs">
            {(kind === "repo" || kind === "fork") && !missing && segs.map((s, i) => { acc += (acc ? "/" : "") + s; const last = i === segs.length - 1; const href = `${last && !isDir ? blobBase : treeBase}/${acc}`;
              return (<span key={i}><a className={last ? "seg last" : "seg"} href={href} target="_blank" rel="noopener">{s}</a>{!last && <span className="sep">/</span>}</span>); })}
            {kind === "branch" && <a className="seg last" href={url} target="_blank" rel="noopener">{full}</a>}
            {kind === "box" && (<><span className="sep">/</span>{segs.map((s, i) => (<span key={i}><span className={i === segs.length - 1 ? "seg last" : "seg"}>{s}</span>{i < segs.length - 1 && <span className="sep">/</span>}</span>))}</>)}
          </span>
          <span className="uact">
            <button type="button" className={copied === "path" ? "ok" : ""} onClick={() => flash("path", full)}>{copied === "path" ? "Copied" : "Copy path"}</button>
            {url && <a href={url} target="_blank" rel="noopener">{kind === "branch" ? "Open branch on GitLab" : kind === "fork" ? "Open on the fork branch" : "Open on GitLab"}</a>}
            {kind === "box" && <button type="button" onClick={() => flash("ls", `ls -la ${full}`)}>{copied === "ls" ? "Copied" : "Copy ls command"}</button>}
          </span>
          {kind === "box" && <pre>{full}</pre>}
        </span>
      )}
    </span>
  );
}
