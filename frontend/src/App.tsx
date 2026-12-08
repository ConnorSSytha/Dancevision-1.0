import { createBrowserRouter, Link, RouterProvider } from "react-router";
import { AppShell } from "@/components/layout/AppShell";
import { EmptyState } from "@/components/ui";
import ComparisonStudioPage from "@/pages/ComparisonStudioPage";
import DashboardPage from "@/pages/DashboardPage";
import ProjectWorkspacePage from "@/pages/ProjectWorkspacePage";
import SettingsPage from "@/pages/SettingsPage";

function NotFound() {
  return (
    <EmptyState
      className="mt-24"
      title="Page not found"
      description="That page doesn't exist."
      action={
        <Link to="/" className="text-sm text-accent hover:underline">
          Back to dashboard
        </Link>
      }
    />
  );
}

const router = createBrowserRouter([
  {
    element: <AppShell />,
    children: [
      { path: "/", element: <DashboardPage /> },
      { path: "/projects/:projectId", element: <ProjectWorkspacePage /> },
      { path: "/projects/:projectId/compare/:comparisonId", element: <ComparisonStudioPage /> },
      { path: "/settings", element: <SettingsPage /> },
      { path: "*", element: <NotFound /> },
    ],
  },
]);

export default function App() {
  return <RouterProvider router={router} />;
}
