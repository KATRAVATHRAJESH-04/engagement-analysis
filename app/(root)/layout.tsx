'use client';

import { ReactNode, useEffect } from 'react';
import { useRouter, usePathname } from 'next/navigation';
import StreamVideoProvider from '@/providers/StreamClientProvider';
import { useAuth } from '@/hooks/useAuth';
import Loader from '@/components/Loader';

const RootLayout = ({ children }: Readonly<{ children: ReactNode }>) => {
  const { user, isLoading } = useAuth();
  const router = useRouter();
  const pathname = usePathname();

  const isMeetingRoute = pathname.startsWith('/meeting/');

  useEffect(() => {
    if (!isLoading && !user && !isMeetingRoute) {
      router.push(`/sign-in?redirect=${encodeURIComponent(pathname)}`);
    }
  }, [user, isLoading, router, pathname, isMeetingRoute]);

  if (!isMeetingRoute && (isLoading || !user)) {
    return (
      <main className="flex h-screen w-full items-center justify-center bg-dark-2">
        <Loader />
      </main>
    );
  }

  return (
    <main>
      <StreamVideoProvider>{children}</StreamVideoProvider>
    </main>
  );
};

export default RootLayout;
