'use client';

import { useEffect, useState } from 'react';
import { useAuth } from '@/providers/AuthProvider';

export const useGuestUser = () => {
  const { user: authUser, isLoading: authLoading } = useAuth();
  const [user, setUser] = useState<{ id: string; username: string; isLoaded: boolean }>({
    id: '',
    username: '',
    isLoaded: false,
  });

  useEffect(() => {
    if (authLoading) return;

    if (authUser) {
      setUser({
        id: authUser.id,
        username: authUser.username,
        isLoaded: true,
      });
      return;
    }

    let storedId = localStorage.getItem('guest_id');
    if (!storedId) {
      storedId = 'guest_' + Math.random().toString(36).substring(2, 9);
      localStorage.setItem('guest_id', storedId);
    }

    let storedUsername = localStorage.getItem('guest_username');
    if (!storedUsername) {
      storedUsername = `Guest ${storedId.substring(6)}`;
      localStorage.setItem('guest_username', storedUsername);
    }

    setUser({
      id: storedId,
      username: storedUsername,
      isLoaded: true,
    });
  }, [authUser, authLoading]);

  return { user, isLoaded: user.isLoaded && !authLoading };
};
