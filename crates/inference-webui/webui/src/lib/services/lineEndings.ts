/** Makes a stream's line endings LF, for a proxy may rewrite them to CRLF and cut a chunk between the two. */
export function lineEndings(): (chunk: string) => string {
  let cut = "";
  return (chunk) => {
    const text = cut + chunk;
    cut = text.endsWith("\r") ? "\r" : "";
    return text.slice(0, text.length - cut.length).replace(/\r\n?/g, "\n");
  };
}
