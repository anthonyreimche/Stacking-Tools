// The element factory both UI modules share. React is the app's instance
// (api.react), handed over at activate(): never bundle a copy.

import type { ElementType, ReactElement, ReactNode } from "react";
import type { SafelightAPI } from "./safelight.ts";

let React!: SafelightAPI["react"];

export function setReact(react: SafelightAPI["react"]): void {
  React = react;
}

export function h(type: ElementType, props?: Record<string, unknown> | null, ...children: ReactNode[]): ReactElement {
  return React.createElement(type, props, ...children);
}
