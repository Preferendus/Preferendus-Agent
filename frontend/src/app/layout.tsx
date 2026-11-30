import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "Elicitation agent",
  description: "Helps you find your true preferences",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>
        {/* <header className="site-header">
          <div className="wrap">
            <h1>EllicitorChat</h1>
          </div>
        </header> */}
        <main>{children}</main>
      </body>
    </html>
  );
}
