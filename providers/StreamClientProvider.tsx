'use client';

import React, { ReactNode } from 'react';
import { WebRTCProvider } from './WebRTCContext';

const StreamVideoProvider = ({ children }: { children: ReactNode }) => {
  return <WebRTCProvider>{children}</WebRTCProvider>;
};

export default StreamVideoProvider;
