import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "No Slop Allowed",
  description: "Any brief. A classic scene. Vertical ads made from old movie frames.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
