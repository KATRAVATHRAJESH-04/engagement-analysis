'use client';

import Image from 'next/image';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { LogIn, LogOut, UserPlus } from 'lucide-react';
import { Sheet, SheetClose, SheetContent, SheetTrigger } from '@/components/ui/sheet';
import { sidebarLinks } from '@/constants';
import { cn } from '@/lib/utils';
import { useAuth } from '@/hooks/useAuth';

const MobileNav = () => {
  const pathname = usePathname();
  const { user, logout } = useAuth();

  return (
    <section className="w-full max-w-[264px]">
      <Sheet>
        <SheetTrigger asChild>
          <Image
            src="/icons/hamburger.svg"
            width={36}
            height={36}
            alt="hamburger icon"
            className="cursor-pointer sm:hidden"
          />
        </SheetTrigger>
        <SheetContent side="left" className="border-none bg-dark-1 text-white">
          <Link href="/" className="flex items-center gap-1">
            <Image
              src="/icons/logo.svg"
              width={32}
              height={32}
              alt="yoom logo"
            />
            <p className="text-[26px] font-extrabold text-white">YOOM</p>
          </Link>
          
          <div className="flex h-[calc(100vh-72px)] flex-col justify-between overflow-y-auto pb-6">
            <section className="flex flex-col gap-4 pt-10 text-white">
              {sidebarLinks.map((item) => {
                const isActive = pathname === item.route;

                return (
                  <SheetClose asChild key={item.route}>
                    <Link
                      href={item.route}
                      className={cn(
                        'flex gap-4 items-center p-3.5 rounded-lg w-full max-w-60 transition-colors',
                        {
                          'bg-blue-1 font-semibold': isActive,
                          'hover:bg-dark-3': !isActive,
                        }
                      )}
                    >
                      <Image
                        src={item.imgURL}
                        alt={item.label}
                        width={20}
                        height={20}
                      />
                      <p className="text-base">{item.label}</p>
                    </Link>
                  </SheetClose>
                );
              })}
            </section>

            <div className="flex flex-col gap-3 pt-6 border-t border-dark-3">
              {user ? (
                <div className="flex flex-col gap-3">
                  <div className="flex items-center gap-3 px-3 py-2 rounded-lg bg-dark-2">
                    <div className="flex h-8 w-8 items-center justify-center rounded-full bg-blue-1 text-sm font-bold">
                      {user.username.slice(0, 2).toUpperCase()}
                    </div>
                    <div className="flex flex-col overflow-hidden">
                      <p className="text-sm font-semibold text-white truncate">{user.username}</p>
                      <p className="text-xs text-slate-400 truncate">{user.email}</p>
                    </div>
                  </div>
                  <SheetClose asChild>
                    <button
                      onClick={() => logout()}
                      className="flex w-full items-center gap-2 rounded-lg bg-red-500/10 p-3 text-sm font-semibold text-red-400 hover:bg-red-500/20"
                    >
                      <LogOut className="h-4 w-4" />
                      Sign Out
                    </button>
                  </SheetClose>
                </div>
              ) : (
                <div className="flex flex-col gap-2">
                  <SheetClose asChild>
                    <Link
                      href="/sign-in"
                      className="flex items-center justify-center gap-2 rounded-lg bg-dark-2 p-3 text-sm font-semibold text-white hover:bg-dark-3"
                    >
                      <LogIn className="h-4 w-4" />
                      Sign In
                    </Link>
                  </SheetClose>
                  <SheetClose asChild>
                    <Link
                      href="/sign-up"
                      className="flex items-center justify-center gap-2 rounded-lg bg-blue-1 p-3 text-sm font-semibold text-white hover:bg-blue-600"
                    >
                      <UserPlus className="h-4 w-4" />
                      Sign Up
                    </Link>
                  </SheetClose>
                </div>
              )}
            </div>
          </div>
        </SheetContent>
      </Sheet>
    </section>
  );
};

export default MobileNav;
