'use client';

import Image from 'next/image';
import Link from 'next/link';
import { LogOut, User as UserIcon, LogIn, UserPlus } from 'lucide-react';
import { useAuth } from '@/hooks/useAuth';
import MobileNav from './MobileNav';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';

const Navbar = () => {
  const { user, logout, isLoading } = useAuth();

  const getInitials = (name: string) => {
    return name ? name.slice(0, 2).toUpperCase() : 'U';
  };

  return (
    <nav className="flex-between fixed z-50 w-full bg-dark-1 px-6 py-4 lg:px-10 border-b border-dark-3/50">
      <Link href="/" className="flex items-center gap-1">
        <Image
          src="/icons/logo.svg"
          width={32}
          height={32}
          alt="yoom logo"
          className="max-sm:size-10"
        />
        <p className="text-[26px] font-extrabold text-white max-sm:hidden tracking-tight">
          YOOM
        </p>
      </Link>
      
      <div className="flex-between gap-4">
        {!isLoading && (
          <>
            {user ? (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <button className="flex items-center gap-2 rounded-full border border-dark-3 bg-dark-2 px-3 py-1.5 transition-all hover:bg-dark-3 focus:outline-none">
                    <div className="flex h-7 w-7 items-center justify-center rounded-full bg-blue-1 text-xs font-bold text-white shadow-md">
                      {getInitials(user.username)}
                    </div>
                    <span className="text-sm font-medium text-white max-sm:hidden">
                      {user.username}
                    </span>
                  </button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="w-56 border-dark-3 bg-dark-1 text-white">
                  <DropdownMenuLabel className="font-normal">
                    <div className="flex flex-col gap-1">
                      <p className="text-sm font-semibold text-white">{user.username}</p>
                      <p className="text-xs text-slate-400 truncate">{user.email}</p>
                    </div>
                  </DropdownMenuLabel>
                  <DropdownMenuSeparator className="bg-dark-3" />
                  <DropdownMenuItem
                    onClick={() => logout()}
                    className="cursor-pointer text-red-400 focus:bg-red-500/10 focus:text-red-300"
                  >
                    <LogOut className="mr-2 h-4 w-4" />
                    <span>Sign Out</span>
                  </DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
            ) : (
              <div className="flex items-center gap-2 max-sm:hidden">
                <Link
                  href="/sign-in"
                  className="flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-sm font-semibold text-white hover:bg-dark-3 transition-colors"
                >
                  <LogIn className="h-4 w-4" />
                  Sign In
                </Link>
                <Link
                  href="/sign-up"
                  className="flex items-center gap-1.5 rounded-lg bg-blue-1 px-3.5 py-1.5 text-sm font-semibold text-white hover:bg-blue-600 transition-colors shadow-md"
                >
                  <UserPlus className="h-4 w-4" />
                  Sign Up
                </Link>
              </div>
            )}
          </>
        )}

        <MobileNav />
      </div>
    </nav>
  );
};

export default Navbar;
