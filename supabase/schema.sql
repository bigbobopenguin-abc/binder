-- Binder: saved users and conversations.
-- Run once in Supabase: SQL Editor -> New query -> paste -> Run.

create table if not exists binder_profiles (
  id      text primary key,
  name    text not null check (char_length(name) between 1 and 40),
  role    text not null check (role in ('Technician', 'Operator', 'Student', 'Supervisor')),
  color   text not null default '#F2C01D',
  created bigint not null
);

create table if not exists binder_chats (
  id        text primary key,
  profile   text not null references binder_profiles(id) on delete cascade,
  title     text not null default '',
  questions jsonb not null default '[]',
  turns     jsonb not null default '[]',
  updated   bigint not null
);

create index if not exists binder_chats_profile_updated on binder_chats (profile, updated desc);

-- Only the Binder server (service-role key) may read or write these tables.
-- With RLS on and no policies, the public anon key gets nothing.
alter table binder_profiles enable row level security;
alter table binder_chats enable row level security;
