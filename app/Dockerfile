# --- build stage ---
FROM mcr.microsoft.com/dotnet/sdk:11.0 AS build
WORKDIR /src

COPY KumoExample.csproj .
RUN dotnet restore

COPY Program.cs .
RUN dotnet publish -c Release -o /app/publish --no-restore

# --- runtime stage ---
FROM mcr.microsoft.com/dotnet/runtime:11.0 AS final
WORKDIR /app
COPY --chown=$APP_UID:$APP_UID --from=build /app/publish .

USER $APP_UID

ENTRYPOINT ["dotnet", "KumoExample.dll"]