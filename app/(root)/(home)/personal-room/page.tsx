"use client";

import { useRouter } from "next/navigation";
import { useGuestUser } from "@/hooks/useGuestUser";

import { useGetCallById } from "@/hooks/useGetCallById";
import { Button } from "@/components/ui/button";
import { useToast } from "@/components/ui/use-toast";
import { saveStoredMeeting } from "@/lib/meeting-store";

const Table = ({
  title,
  description,
}: {
  title: string;
  description: string;
}) => {
  return (
    <div className="flex flex-col items-start gap-2 xl:flex-row">
      <h1 className="text-base font-medium text-sky-1 lg:text-xl xl:min-w-32">
        {title}:
      </h1>
      <h1 className="truncate text-sm font-bold max-sm:max-w-[320px] lg:text-xl">
        {description}
      </h1>
    </div>
  );
};

const PersonalRoom = () => {
  const router = useRouter();
  const { user } = useGuestUser();
  const { toast } = useToast();

  const meetingId = user?.id || 'personal-room';

  const { call } = useGetCallById(meetingId);

  const startRoom = async () => {
    if (!user) return;

    saveStoredMeeting({
      id: meetingId,
      startsAt: new Date().toISOString(),
      description: `${user.username}'s Personal Room`,
      createdById: user.id,
      createdByName: user.username,
      isPersonalRoom: true,
    });

    try {
      await fetch(`/api/meetings/${encodeURIComponent(meetingId)}/record`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          type: 'session-start',
          hostId: user.id,
          title: `${user.username}'s Personal Room`,
          startedAt: new Date().toISOString(),
        }),
      });
    } catch (err) {
      console.error('Failed to register personal session start:', err);
    }

    router.push(`/meeting/${meetingId}?personal=true`);
  };

  const baseUrl = process.env.NEXT_PUBLIC_BASE_URL || (typeof window !== 'undefined' ? window.location.origin : '');
  const meetingLink = `${baseUrl}/meeting/${meetingId}?personal=true`;

  return (
    <section className="flex size-full flex-col gap-10 text-white">
      <h1 className="text-xl font-bold lg:text-3xl">Personal Meeting Room</h1>
      <div className="flex w-full flex-col gap-8 xl:max-w-[900px]">
        <Table title="Topic" description={`${user?.username}'s Meeting Room`} />
        <Table title="Meeting ID" description={meetingId} />
        <Table title="Invite Link" description={meetingLink} />
      </div>
      <div className="flex gap-5">
        <Button className="bg-blue-1 hover:bg-blue-600" onClick={startRoom}>
          Start Meeting
        </Button>
        <Button
          className="bg-dark-3 hover:bg-dark-4"
          onClick={() => {
            navigator.clipboard.writeText(meetingLink);
            toast({
              title: "Link Copied",
            });
          }}
        >
          Copy Invitation
        </Button>
      </div>
    </section>
  );
};

export default PersonalRoom;
