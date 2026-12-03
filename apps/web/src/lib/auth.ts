const DEV_MODE = !process.env.WORKOS_CLIENT_ID;

interface DevUser {
  id: string;
  email: string;
  firstName: string | null;
  lastName: string | null;
}

const DEV_USER: DevUser = {
  id: "dev-user",
  email: "dev@infergy.local",
  firstName: "Dev",
  lastName: "User",
};

export async function getUser(): Promise<DevUser | null> {
  if (DEV_MODE) return DEV_USER;

  const { withAuth } = await import("@workos-inc/authkit-nextjs");
  const { user } = await withAuth();
  return user as DevUser | null;
}

export async function getSignInUrlSafe(): Promise<string> {
  if (DEV_MODE) return "/dashboard";

  const { getSignInUrl } = await import("@workos-inc/authkit-nextjs");
  return getSignInUrl();
}
