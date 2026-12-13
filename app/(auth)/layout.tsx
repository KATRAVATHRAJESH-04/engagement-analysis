import { ReactNode } from 'react';
import Image from 'next/image';
import Link from 'next/link';

export default function AuthLayout({ children }: { children: ReactNode }) {
  return (
    <main className="relative flex min-h-screen w-full flex-col items-center justify-center bg-dark-2 p-4 font-sans text-white">
      {/* Background aesthetic decorative gradients */}
      <div className="absolute top-10 left-1/2 -translate-x-1/2 h-72 w-72 rounded-full bg-blue-600/10 blur-[120px] pointer-events-none" />
      <div className="absolute bottom-10 right-10 h-64 w-64 rounded-full bg-purple-600/10 blur-[100px] pointer-events-none" />

      <div className="z-10 mb-8 flex items-center gap-2">
        <Link href="/" className="flex items-center gap-2 transition-transform hover:scale-105">
          <Image src="/icons/logo.svg" width={40} height={40} alt="YOOM logo" />
          <span className="text-3xl font-extrabold tracking-tight text-white">
            YOOM
          </span>
        </Link>
      </div>

      <div className="z-10 w-full max-w-md rounded-2xl border border-dark-3 bg-dark-1/90 p-8 shadow-2xl backdrop-blur-xl">
        {children}
      </div>
    </main>
  );
}
