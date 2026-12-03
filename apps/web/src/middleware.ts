import { NextResponse, type NextRequest } from "next/server";

const DEV_MODE = !process.env.WORKOS_CLIENT_ID;

function devMiddleware(req: NextRequest) {
  return NextResponse.next();
}

export default async function middleware(req: NextRequest) {
  if (DEV_MODE) return devMiddleware(req);

  const { authkitMiddleware } = await import("@workos-inc/authkit-nextjs");
  return authkitMiddleware({
    middlewareAuth: {
      enabled: true,
      unauthenticatedPaths: ["/", "/login"],
    },
  })(req);
}

export const config = {
  matcher: [
    "/((?!_next/static|_next/image|favicon.ico|callback).*)",
  ],
};
